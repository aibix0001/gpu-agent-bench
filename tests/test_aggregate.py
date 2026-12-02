import json
from datetime import date

from gpu_agent_bench.aggregate import aggregate, main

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
