import json
import os
import time

from gpu_agent_bench.agent_tasks import Stage, agent_env, run_all


def test_values_merged_in_order(tmp_path):
    stages = [
        Stage("one", ("a",), lambda d: {"a": 1}),
        Stage("two", ("b",), lambda d: {"b": True}),
    ]
    result = run_all(tmp_path, stages)
    assert result["values"] == {"a": 1, "b": True}
    assert set(result["stage_seconds"]) == {"one", "two"}
    assert result["errors"] == {} and result["evals"] == []
    assert (tmp_path / "one").is_dir()


def test_evals_moved_to_top_level(tmp_path):
    stages = [Stage("s", ("a",), lambda d: {"a": 1, "evals": [{"x": 1}]})]
    result = run_all(tmp_path, stages)
    assert result["values"] == {"a": 1}
    assert result["evals"] == [{"x": 1}]


def test_crash_records_class_only(tmp_path):
    def boom(d):
        raise ValueError("/home/x/secret path")

    result = run_all(tmp_path, [Stage("s", ("k",), boom)])
    assert result["values"]["k"] is None
    assert result["errors"] == {"s": "ValueError"}
    assert "/home" not in json.dumps(result)


def test_timeout(tmp_path):
    def slow(d):
        time.sleep(3)
        return {"k": 1}

    stages = [Stage("s", ("k",), slow), Stage("t", ("v",), lambda d: {"v": 2})]
    result = run_all(tmp_path, stages, stage_timeout_s=1)
    assert result["errors"]["s"] == "TimeoutError"
    assert result["values"] == {"k": None, "v": 2}


def test_on_stage_called(tmp_path):
    seen = []
    run_all(tmp_path, [Stage("s", ("k",), lambda d: {"k": 1})], on_stage=seen.append)
    assert seen == ["s"]


def test_agent_env_beats_dotenv(tmp_path, monkeypatch):
    from harness.config import load_settings

    (tmp_path / ".env").write_text("HARNESS_MODEL=other\nOPENAI_BASE_URL=http://dotenv/v1\n")
    monkeypatch.chdir(tmp_path)
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "HARNESS_MODEL", "HARNESS_THINKING"):
        monkeypatch.delenv(name, raising=False)
    before = dict(os.environ)
    with agent_env("http://x/v1", "m", "chat_template_kwargs"):
        assert load_settings().model == "m"
        assert os.environ["OPENAI_API_KEY"] == "local"
    # load_dotenv inside the block may have set other names; the four are restored
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY", "HARNESS_MODEL", "HARNESS_THINKING"):
        assert os.environ.get(name) == before.get(name)


def test_agent_env_no_proxy_set_append_restore(monkeypatch):  # final review I3
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.setenv("no_proxy", "corp.example")
    with agent_env("http://x/v1", "m", "chat_template_kwargs"):
        assert os.environ["NO_PROXY"] == "127.0.0.1,localhost"
        assert os.environ["no_proxy"] == "corp.example,127.0.0.1,localhost"
    assert "NO_PROXY" not in os.environ and os.environ["no_proxy"] == "corp.example"


def test_malformed_stage_return_costs_only_that_stage(tmp_path):  # final review M1
    stages = [
        Stage("bad", ("a",), lambda d: {"a": 1, "evals": None}),
        Stage("good", ("b",), lambda d: {"b": 2}),
    ]
    result = run_all(tmp_path, stages)
    assert result["errors"] == {"bad": "TypeError"}
    assert result["values"] == {"a": None, "b": 2} and result["evals"] == []
