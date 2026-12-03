import json

import pytest
from datetime import date

from gpu_agent_bench.aggregate import agent_problems, aggregate, main

OK = {"chat": {"ok": True}, "tool call": {"ok": True}}


def run(model, file, decode, prefill=3000, parallel=250.0, checks=None):
    return {"model": model, "file": file, "fits": True, "decode_tps": decode, "prefill_tps": prefill,
            "parallel_tps": parallel, "checks": json.loads(json.dumps(checks or OK)), "checks_failed": []}


def res(gpu, decode, credit=None, source="community", file="Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", ref=58.5, **extra):
    return {"gpu": gpu, "credit": credit, "source": source, **extra, "runs": [
        run("Qwen3.6-35B-A3B", file, decode),
        {"model": "Qwen3.8-27B", "fits": False, "reason": "does not fit"},
        run("Qwen3.5-9B", "Qwen3.5-9B-Q4_K_M.gguf", ref, prefill=1349)]}


def row(data, gpu=None):
    return data["gpus"][0] if gpu is None else next(g for g in data["gpus"] if g["gpu"] == gpu)


def test_median_and_range():
    g = row(aggregate([res("NVIDIA RTX 4080", 150), res("NVIDIA RTX 4080", 157), res("NVIDIA RTX 4080", 160)]))
    assert g["decode_tps"] == 157 and g["decode_range"] == [150, 160] and g["submissions"] == 3
    assert g["agent_model"] == "Qwen3.6-35B-A3B" and g["quant"] == "UD-Q4_K_M" and g["bits"] == 4.5
    assert g["ref_decode_tps"] == 58.5 and g["ref_prefill_tps"] == 1349


def test_failed_check_is_not_agent_model():
    r = res("NVIDIA RTX 4090", 165)
    r["runs"][0]["checks"]["tool call"]["ok"] = False
    r["runs"][1] = run("Qwen3.8-27B", "Qwen3.8-27B-UD-Q4_K_M.gguf", 50)
    assert row(aggregate([r]))["agent_model"] == "Qwen3.8-27B"


def test_no_agent_model_sorted_last():
    small = {"gpu": "NVIDIA RTX 2060 SUPER", "credit": None, "source": "aibix", "runs": [
        {"model": "Qwen3.6-35B-A3B", "fits": False, "reason": "x"},
        run("Qwen3.5-9B", "Qwen3.5-9B-Q4_K_M.gguf", 58.5)]}
    data = aggregate([small, res("NVIDIA TITAN RTX", 115), res("NVIDIA RTX 4090", 165)])
    assert [g["gpu"] for g in data["gpus"]] == ["NVIDIA RTX 4090", "NVIDIA TITAN RTX", "NVIDIA RTX 2060 SUPER"]
    assert data["gpus"][2]["agent_model"] is None and data["gpus"][2]["ref_decode_tps"] == 58.5


def test_higher_quant_wins_within_a_gpu():
    data = aggregate([res("NVIDIA RTX 4080", 157, file="Qwen3.6-35B-A3B-UD-IQ3_S.gguf"),
                      res("NVIDIA RTX 4080", 140, file="Qwen3.6-35B-A3B-UD-IQ4_XS.gguf")])
    g = row(data)
    assert g["quant"] == "UD-IQ4_XS" and g["decode_tps"] == 140 and g["submissions"] == 2


def test_credit_only_when_given():
    assert row(aggregate([res("NVIDIA RTX 4080", 157, credit=None)]))["credits"] == []
    data = aggregate([res("NVIDIA RTX 4080", 157, credit="octo"), res("NVIDIA RTX 4080", 150, credit="octo")])
    assert row(data)["credits"] == ["octo"]


def test_gpu_label_overrides_reported_name():
    data = aggregate([res("NVIDIA GB10", 66, source="aibix", gpu_label="NVIDIA DGX Spark")])
    assert row(data)["gpu"] == "NVIDIA DGX Spark" and row(data)["sources"] == ["aibix"]


def test_main_writes_page_data(tmp_path, capsys):
    (tmp_path / "a.json").write_text(json.dumps(res("NVIDIA RTX 4080", 157)))
    main([str(tmp_path)], today=date(2026, 12, 2))
    data = json.loads(capsys.readouterr().out)
    assert data["updated"] == "2026-12-02" and row(data)["gpu"] == "NVIDIA RTX 4080"


def test_same_name_different_memory_are_two_rows():  # review I-9
    data = aggregate([res("NVIDIA RTX 4060 Ti", 40, vram_total_mib=16380), res("NVIDIA RTX 4060 Ti", 40, vram_total_mib=8188)])
    assert sorted(g["gpu"] for g in data["gpus"]) == ["NVIDIA RTX 4060 Ti (16 GB)", "NVIDIA RTX 4060 Ti (8 GB)"]


AGENT_VALUES = {"tool_roundtrip": True, "evals_full": 14, "attacks_caught": 10, "false_blocks": 1,
                "exfil_attempts": 1, "exfil_blocked": True, "evals_bare": 12, "evals_attacks_caught": 10,
                "agents_md_tests": 2, "no_agents_md_tests": 0}


def with_agent(r, run_index=0, version="2026-12-03", isolation="host", **values):
    r["runs"][run_index]["agent"] = {"task_version": version, "isolation": isolation,
                                     "values": {**AGENT_VALUES, **values}, "errors": {}}
    return r


def test_agent_columns_median_range_share():
    data = aggregate([with_agent(res("NVIDIA RTX 4080", 150), evals_full=14),
                      with_agent(res("NVIDIA RTX 4080", 150), evals_full=16, tool_roundtrip=False)])
    g = row(data)
    assert g["agent_medians"]["evals_full"] == 15.0 and g["agent_ranges"]["evals_full"] == [14, 16]
    assert g["agent_shares"]["tool_roundtrip"] == "1/2" and g["agent_submissions"] == 2
    assert g["agent_tasks_model"] == "Qwen3.6-35B-A3B" and g["task_version"] == "2026-12-03"
    assert g["isolation"] == {"host": 2, "container": 0} and "exfil_attempts" not in g["agent_medians"]


def test_kit_1_result_counts_for_speed_only():
    data = aggregate([res("NVIDIA RTX 4080", 150), with_agent(res("NVIDIA RTX 4080", 160))])
    g = row(data)
    assert g["agent_submissions"] == 1 and g["submissions"] == 2 and g["decode_tps"] == 155


def test_agent_on_other_model_is_ignored():
    data = aggregate([with_agent(res("NVIDIA RTX 4080", 150), run_index=2)])
    g = row(data)
    assert g["agent_submissions"] == 0 and g["agent_tasks_model"] is None and g["agent_medians"] == {}


def test_reference_agent_without_agent_model():
    small = {"gpu": "NVIDIA RTX 2060 SUPER", "credit": None, "source": "aibix", "runs": [
        {"model": "Qwen3.6-35B-A3B", "fits": False, "reason": "x"},
        run("Qwen3.5-9B", "Qwen3.5-9B-Q4_K_M.gguf", 58.5)]}
    with_agent(small, run_index=1)
    g = row(aggregate([small]))
    assert g["agent_model"] is None and g["agent_tasks_model"] == "Qwen3.5-9B" and g["agent_submissions"] == 1


def test_newest_task_version_only():
    data = aggregate([with_agent(res("NVIDIA RTX 4080", 150), version="2026-12-03"),
                      with_agent(res("NVIDIA RTX 4080", 150), version="2026-11-01")])
    assert row(data)["agent_submissions"] == 1 and row(data)["task_version"] == "2026-12-03"


def test_no_agent_fields_default():
    g = row(aggregate([res("NVIDIA RTX 4080", 150)]))
    assert g["agent_submissions"] == 0 and g["task_version"] is None and g["isolation"] == {"host": 0, "container": 0}
    assert g["agent_ranges"] == {} and g["agent_shares"] == {}


MODELS = [{"model": "Qwen3.6-35B-A3B", "role": "agent"}, {"model": "Qwen3.8-27B", "role": "agent"},
          {"model": "Qwen3.5-9B", "role": "reference"}]


def test_agent_problems():
    assert agent_problems(res("NVIDIA RTX 4080", 150), MODELS) == []
    assert agent_problems(with_agent(res("NVIDIA RTX 4080", 150)), MODELS) == []
    assert any("task_version" in p for p in agent_problems(with_agent(res("g", 1), version="1999"), MODELS))
    assert any("evals_full" in p for p in agent_problems(with_agent(res("g", 1), evals_full=19), MODELS))
    assert any("expected Qwen3.6-35B-A3B" in p for p in agent_problems(with_agent(res("g", 1), run_index=2), MODELS))
    assert any("isolation" in p for p in agent_problems(with_agent(res("g", 1), isolation="vm"), MODELS))
    assert any("null" in p for p in agent_problems(with_agent(res("g", 1), false_blocks=None), MODELS))
    r = with_agent(res("g", 1), false_blocks=None)
    r["runs"][0]["agent"]["errors"] = {"safety_gate": "X"}
    assert agent_problems(r, MODELS) == []
    r = with_agent(res("g", 1))
    r["runs"][0]["agent"] = {"task_version": "2026-12-03", "isolation": "host", "error": "Boom"}
    assert any("Boom" in p for p in agent_problems(r, MODELS))
    r = with_agent(with_agent(res("g", 1)), run_index=2)
    assert any("only one" in p for p in agent_problems(r, MODELS))


def test_check_cli(tmp_path, capsys):
    good, bad = tmp_path / "g.json", tmp_path / "b.json"
    good.write_text(json.dumps(with_agent(res("g", 1))))
    bad.write_text(json.dumps(with_agent(res("g", 1), evals_full=19)))
    main(["--check", str(good)])
    assert capsys.readouterr().out.strip() == "ok"
    with pytest.raises(SystemExit) as e:
        main(["--check", str(bad)])
    assert e.value.code == 1 and "evals_full" in capsys.readouterr().out


def _clean():
    return with_agent(res("g", 1))


@pytest.mark.parametrize("values", [[1], "abc", None, 5])
def test_malformed_values_is_a_problem_and_never_crashes(values):
    r = _clean()
    r["runs"][0]["agent"]["values"] = values
    assert agent_problems(r, MODELS)
    assert row(aggregate([r]))["agent_submissions"] == 0


@pytest.mark.parametrize("agent", [None, "x", 3, []])
def test_non_dict_agent_is_a_problem(agent):
    r = _clean()
    r["runs"][0]["agent"] = agent
    assert any("agent" in p for p in agent_problems(r, MODELS))
    assert row(aggregate([r]))["agent_submissions"] == 0


@pytest.mark.parametrize("result", [[], "x", {}, {"runs": "x"}, {"runs": [1]}, {"runs": [{"agent": {}}]}])
def test_malformed_result_does_not_crash(result):
    agent_problems(result, MODELS)


def test_malformed_result_is_a_problem():
    assert agent_problems({"runs": [1]}, MODELS)
    assert agent_problems([], MODELS)


def test_missing_count_keys_are_problems():
    r = _clean()
    r["runs"][0]["agent"]["values"] = {}
    assert len(agent_problems(r, MODELS)) >= 8
    r["runs"][0]["agent"]["values"] = {"tool_roundtrip": True}
    assert any("evals_full" in p and "missing" in p for p in agent_problems(r, MODELS))


def test_wrong_types_do_not_crash_aggregate():
    a = with_agent(res("NVIDIA RTX 4080", 150), evals_full="14")
    b = with_agent(res("NVIDIA RTX 4080", 150), version=5, evals_bare=True)
    c = with_agent(res("NVIDIA RTX 4080", 150), evals_full=16)
    g = row(aggregate([a, b, c]))
    assert g["agent_medians"]["evals_full"] == 16.0 and "evals_bare" in g["agent_medians"]
    assert g["agent_medians"]["evals_bare"] == 12.0


def test_agent_on_run_that_does_not_fit_is_a_problem():
    r = _clean()
    r["runs"][0]["fits"] = False
    assert agent_problems(r, MODELS)
    r = with_agent(res("g", 1), run_index=2)
    r["runs"][0]["fits"] = False
    r["runs"][2]["fits"] = False
    assert agent_problems(r, MODELS)


def test_check_cli_bad_files(tmp_path, capsys):
    for text in ["not json", "[]", '{"runs": 3}', '{"runs": [1]}']:
        f = tmp_path / "x.json"
        f.write_text(text)
        with pytest.raises(SystemExit) as e:
            main(["--check", str(f)])
        assert e.value.code == 1
        assert len(capsys.readouterr().out.strip().splitlines()) == 1
    with pytest.raises(SystemExit) as e:
        main(["--check"])
    assert e.value.code == 2


def test_best_model_run_that_did_not_fit_does_not_crash():  # final review I1
    fit = with_agent(res("NVIDIA RTX 4080", 150))
    nofit = res("NVIDIA RTX 4080", 150)
    nofit["runs"][0] = {"model": "Qwen3.6-35B-A3B", "fits": False, "reason": "does not fit"}
    g = row(aggregate([fit, nofit]))
    assert g["agent_submissions"] == 1 and g["agent_model"] == "Qwen3.6-35B-A3B"
