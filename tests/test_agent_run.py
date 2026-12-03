import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from gpu_agent_bench import agent_run
from gpu_agent_bench.agent_tasks import TASK_VERSION

RESULT = {"values": {"a": 1}, "evals": [], "stage_seconds": {"s": 0.1}, "errors": {}}


@pytest.mark.parametrize(
    "flag,tty,docker_ok,answer,expected",
    [
        ("host", False, False, None, "host"),
        (None, False, True, None, "skip"),
        (None, True, False, "c", "skip"),
        (None, True, True, "c", "container"),
        (None, True, True, " H ", "host"),
        (None, True, True, "S", "skip"),
        (None, True, True, "x", "skip"),
    ],
)
def test_choose_isolation(flag, tty, docker_ok, answer, expected):
    ask = lambda prompt: answer  # noqa: E731
    assert agent_run.choose_isolation(flag, tty, docker_ok, ask) == expected


def test_prompt_text_with_and_without_container():
    prompts = []
    agent_run.choose_isolation(None, True, True, lambda p: prompts.append(p) or "s")
    agent_run.choose_isolation(None, True, False, lambda p: prompts.append(p) or "s")
    assert prompts[0] == "[h] run on this machine  [c] run in a Docker container  [s] skip: "
    assert prompts[1] == "[h] run on this machine  [s] skip: "


def test_warning_printed_when_asking_or_flag_accepts(capsys):
    agent_run.choose_isolation("host", True, True)
    assert agent_run.WARNING in capsys.readouterr().out
    agent_run.choose_isolation("container", False, True)
    assert agent_run.WARNING in capsys.readouterr().out
    agent_run.choose_isolation(None, True, True, lambda p: "s")
    assert agent_run.WARNING in capsys.readouterr().out


def test_warning_not_printed_for_skip_or_no_tty(capsys):
    agent_run.choose_isolation("skip", True, True)
    agent_run.choose_isolation(None, False, True)
    assert capsys.readouterr().out == ""


def test_warning_text_is_accurate():
    assert "not limited to that folder" in agent_run.WARNING
    assert "temporary" not in agent_run.WARNING
    assert "delete command" in agent_run.WARNING


def test_container_flag_without_docker_exits():
    with pytest.raises(SystemExit) as exc:
        agent_run.choose_isolation("container", True, False)
    assert exc.value.code == 2


def test_docker_unavailable_off_linux(monkeypatch):
    monkeypatch.setattr(agent_run.sys, "platform", "darwin")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("docker called"))
    assert agent_run.docker_available() is False


def test_docker_available_checks_docker_info(monkeypatch):
    monkeypatch.setattr(agent_run.sys, "platform", "linux")
    calls = []

    def fake(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", fake)
    assert agent_run.docker_available() is True
    assert calls[0][0] == ["docker", "info"] and calls[0][1]["timeout"] == 10

    def missing(cmd, **kw):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", missing)
    assert agent_run.docker_available() is False


def test_skip_returns_none(tmp_path):
    assert agent_run.run_agent_tasks("u", "m", "skip", tmp_path) is None


def test_host_result_shape_and_env(monkeypatch, tmp_path):
    seen = {}

    def fake_run_all(workdir, on_stage=None):
        seen["workdir"] = workdir
        seen["env"] = {k: os.environ.get(k) for k in ("OPENAI_BASE_URL", "HARNESS_MODEL", "HARNESS_THINKING")}
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "run_all", fake_run_all)
    out = agent_run.run_agent_tasks("http://x/v1", "mod", "host", tmp_path)
    assert seen["workdir"] == tmp_path / "agent"
    assert seen["env"] == {
        "OPENAI_BASE_URL": "http://x/v1",
        "HARNESS_MODEL": "mod",
        "HARNESS_THINKING": "chat_template_kwargs",
    }
    assert set(out) == {"task_version", "isolation", "seconds", "values", "evals", "stage_seconds", "errors"}
    assert out["task_version"] == TASK_VERSION and out["isolation"] == "host"
    assert out["seconds"] == round(out["seconds"], 1)
    assert not (tmp_path / "agent").exists()


def test_host_workdir_removed(monkeypatch, tmp_path):
    def boom(workdir, on_stage=None):
        (workdir / "junk").mkdir(parents=True)
        raise RuntimeError("x")

    monkeypatch.setattr(agent_run, "run_all", boom)
    with pytest.raises(RuntimeError):
        agent_run.run_agent_tasks("u", "m", "host", tmp_path)
    assert not (tmp_path / "agent").exists()


def test_stale_workdir_removed(monkeypatch, tmp_path):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "stale.txt").write_text("old")
    seen = {}

    def fake(workdir, on_stage=None):
        seen["stale"] = (tmp_path / "agent" / "stale.txt").exists()
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "run_all", fake)
    agent_run.run_agent_tasks("u", "m", "host", tmp_path)
    assert seen["stale"] is False


def test_temp_files_stay_in_workdir_and_are_restored(monkeypatch, tmp_path):
    monkeypatch.setenv("TMPDIR", "/before")
    monkeypatch.setattr(tempfile, "tempdir", None)
    seen = {}

    def fake(workdir, on_stage=None):
        seen["env"] = os.environ["TMPDIR"]
        seen["tempdir"] = tempfile.tempdir
        seen["exists"] = Path(os.environ["TMPDIR"]).is_dir()
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "run_all", fake)
    agent_run.run_agent_tasks("u", "m", "host", tmp_path)
    expected = str(tmp_path / "agent" / "tmp")
    assert seen == {"env": expected, "tempdir": expected, "exists": True}
    assert os.environ["TMPDIR"] == "/before"
    assert tempfile.tempdir is None


def test_temp_env_unset_is_restored(monkeypatch, tmp_path):
    monkeypatch.delenv("TMPDIR", raising=False)
    monkeypatch.setattr(agent_run, "run_all", lambda w, on_stage=None: dict(RESULT))
    agent_run.run_agent_tasks("u", "m", "host", tmp_path)
    assert "TMPDIR" not in os.environ


def test_container_commands(monkeypatch, tmp_path):
    calls = []

    def fake(cmd, **kw):
        calls.append((cmd, kw))
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(RESULT) + "\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake)
    out = agent_run.run_agent_tasks("http://127.0.0.1:8080/v1", "mod", "container", tmp_path)
    build, run = calls[0][0], calls[1][0]
    kit = Path(agent_run.__file__).parents[2]
    assert (kit / "pyproject.toml").exists()
    assert build == [
        "docker", "build", "-t", "gpu-agent-bench-agent:2.0.0",
        "-f", str(kit / "Dockerfile.agent"), str(kit),
    ]
    assert "capture_output" not in calls[0][1] and "stdout" not in calls[0][1]
    assert run == [
        "docker", "run", "--rm", "--network", "host",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "512",
        "gpu-agent-bench-agent:2.0.0",
        "python", "-m", "gpu_agent_bench.agent_run", "--inside",
        "--base-url", "http://127.0.0.1:8080/v1", "--model", "mod",
    ]
    assert calls[1][1]["stdout"] == subprocess.PIPE and "stderr" not in calls[1][1]
    assert not calls[1][1].get("capture_output")  # the child's stage lines reach the terminal
    assert set(out) == {"task_version", "isolation", "seconds", "values", "evals", "stage_seconds", "errors"}
    assert out["isolation"] == "container" and out["values"] == {"a": 1}


def test_container_failure_message_has_no_stderr(monkeypatch, tmp_path):
    def fake(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 1 if cmd[1] == "run" else 0, stdout="", stderr="SECRET")

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(RuntimeError) as exc:
        agent_run.run_agent_tasks("u", "m", "container", tmp_path)
    assert str(exc.value) == "container run failed"


def test_inside_prints_one_json_line(monkeypatch, capsys):
    seen = {}

    def fake(base_url, model, workdir):
        seen["args"] = (base_url, model, workdir)
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "_run_host", fake)
    agent_run.main(["--inside", "--base-url", "u", "--model", "m"])
    out = capsys.readouterr().out
    assert json.loads(out) == RESULT and out.count("\n") == 1
    assert seen["args"] == ("u", "m", Path("/work"))


def test_relative_workdir_is_resolved(monkeypatch, tmp_path):  # final review I2
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake(workdir, on_stage=None):
        seen["workdir"] = workdir
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "run_all", fake)
    agent_run.run_agent_tasks("u", "m", "host", Path("rel"))
    assert seen["workdir"].is_absolute() and seen["workdir"] == (tmp_path / "rel" / "agent").resolve()


def test_inside_stdout_stays_one_json_line_when_a_stage_prints(monkeypatch, capsys):  # final review I4
    def noisy(base_url, model, workdir):
        print("stray output")
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "_run_host", noisy)
    agent_run.main(["--inside", "--base-url", "u", "--model", "m"])
    captured = capsys.readouterr()
    assert json.loads(captured.out) == RESULT and captured.out.count("\n") == 1
    assert "stray output" in captured.err


def test_host_prints_one_line_per_stage(monkeypatch, tmp_path, capsys):  # final review I6
    def fake(workdir, on_stage=None):
        on_stage("tool_call")
        on_stage("agent_loop")
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "run_all", fake)
    agent_run.run_agent_tasks("u", "m", "host", tmp_path)
    n = len(agent_run.STAGES)
    assert capsys.readouterr().out == f"    stage 1/{n} tool_call ...\n    stage 2/{n} agent_loop ...\n"


def test_inside_stage_lines_go_to_stderr(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(agent_run, "_WORK", tmp_path)
    def fake(workdir, on_stage=None):
        on_stage("tool_call")
        return dict(RESULT)

    monkeypatch.setattr(agent_run, "run_all", fake)
    agent_run.main(["--inside", "--base-url", "u", "--model", "m"])
    captured = capsys.readouterr()
    assert json.loads(captured.out) == RESULT and "stage 1/" in captured.err
