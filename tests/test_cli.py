import json

import httpx
from pathlib import Path

import pytest

from gpu_agent_bench import cli
from gpu_agent_bench.detect import GPU, Unsupported
from gpu_agent_bench.engine import StartFailed

PROBE = {"checks": {"chat": {"ok": True, "detail": "ok"}}, "checks_failed": [], "decode_tps": 100.0,
         "decode_runs": [{"decode_tps": 100.0}], "ttft_ms": 50, "prefill_tps": 3000, "parallel_tps": 250.0}


class Fakes:
    def __init__(self, tmp, monkeypatch):
        self.tmp, self.downloads, self.started, self.fail = tmp, [], [], set()
        self.gpu = GPU("NVIDIA RTX 4090", 24564, 300, "595.71", "linux-x64")
        fakes = self

        class FakeServer:
            def __init__(self, binary, model, log, timeout_s=600, device=None):
                self.model, self.base_url, self.pid, self.port, self.load_s = model, "http://127.0.0.1:1/v1", 1, 1, 2.0

            def __enter__(self):
                fakes.started.append(self.model.name)
                if any(f in self.model.name for f in fakes.fail):
                    raise StartFailed("llama_model_load: error loading model: failed to allocate CUDA0 buffer", oom=True)
                return self

            def __exit__(self, *a):
                pass

        monkeypatch.setattr(cli, "detect", lambda: self.gpu)
        monkeypatch.setattr(cli, "fetch", lambda asset, cache: self._dl(asset.tag) or Path("/fake/llama-server"))
        monkeypatch.setattr(cli, "download_model", lambda cand, cache: self._dl(cand.file) or Path("/m") / cand.file)
        monkeypatch.setattr(cli, "check_disk", lambda plan, cache: None)
        monkeypatch.setattr(cli, "Server", FakeServer)
        monkeypatch.setattr(cli, "vram_used_mib", lambda: 20000)
        monkeypatch.setattr(cli, "run_probe", lambda base_url, model: dict(PROBE))
        monkeypatch.setattr(cli, "check_device", lambda binary, device: None)

    def _dl(self, name):
        self.downloads.append(name)

    def start_fails_for(self, part):
        self.fail.add(part)

    def driver(self, version):
        self.gpu = GPU(self.gpu.name, self.gpu.vram_total_mib, self.gpu.vram_used_mib, version, self.gpu.platform)

    def result(self):
        return json.loads(next(self.tmp.glob("bench-result-*.json")).read_text())


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    return Fakes(tmp_path, monkeypatch)


def test_cli_full_run(fakes):
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 0
    r = fakes.result()
    assert [run["model"] for run in r["runs"]] == ["Qwen3.6-35B-A3B", "Qwen3.8-27B", "Qwen3.5-9B"]
    run = r["runs"][0]
    assert run["file"].endswith("UD-Q4_K_M.gguf") and run["fits"] and run["vram_used_mib"] == 20000
    assert run["decode_tps"] == 100.0 and run["load_s"] == 2.0 and len(run["sha256"]) == 64


def test_cli_falls_through_to_next_candidate(fakes):  # Review Focus 4
    fakes.start_fails_for("UD-Q4_K_M")  # 35B Q4_K_M and 27B Q4_K_M fail to start
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 0
    runs = fakes.result()["runs"]
    assert runs[0]["file"].endswith("UD-IQ4_XS.gguf") and runs[0]["fits"]
    assert runs[1] == {"model": "Qwen3.8-27B", "fits": False,
                       "reason": "llama_model_load: error loading model: failed to allocate CUDA0 buffer"}


def test_cli_records_does_not_fit(fakes):
    fakes.gpu = GPU("NVIDIA RTX 2060 SUPER", 8192, 300, "595.71", "linux-x64")
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 0
    runs = fakes.result()["runs"]
    assert runs[0] == {"model": "Qwen3.6-35B-A3B", "fits": False, "reason": "does not fit in 7892 MiB"}
    assert runs[2]["fits"] and fakes.started == ["Qwen3.5-9B-Q4_K_M.gguf"]


def test_cli_driver_too_old_exits_2(fakes, capsys):  # Review Focus 2
    fakes.driver("550.54")
    assert cli.main(["--yes", "--out", str(fakes.tmp)]) == 2 and fakes.downloads == []
    assert "570.26" in capsys.readouterr().out


def test_cli_unsupported_exits_2(fakes, monkeypatch):
    def boom():
        raise Unsupported("no GPU; see howto/linux-intel-amd.md")
    monkeypatch.setattr(cli, "detect", boom)
    assert cli.main(["--yes"]) == 2 and fakes.downloads == []


def test_cli_asks_before_download(fakes, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert cli.main(["--out", str(fakes.tmp)]) == 1 and fakes.downloads == []


def test_cli_prints_issue_link(fakes, capsys):
    cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")])
    assert "https://github.com/aibix0001/gpu-agent-bench/issues/new?template=result.yml" in capsys.readouterr().out


def test_cli_probe_only(fakes, monkeypatch):
    monkeypatch.setattr(cli, "detect", lambda: pytest.fail("probe-only must not need a supported GPU"))
    assert cli.main(["--probe-only", "--base-url", "http://127.0.0.1:8080/v1", "--model-file",
                     "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "--gpu", "AMD Radeon RX 7900 XTX",
                     "--out", str(fakes.tmp)]) == 0
    r = fakes.result()
    assert r["gpu"] == "AMD Radeon RX 7900 XTX" and r["backend"] == "manual"
    assert r["runs"][0]["model"] == "Qwen3.6-35B-A3B" and r["runs"][0]["decode_tps"] == 100.0


def test_cli_probe_only_records_server_build(fakes, monkeypatch):
    monkeypatch.setattr(cli, "run_probe", lambda base_url, model: {**PROBE, "server": {"build": "b12774-171527522"}})
    cli.main(["--probe-only", "--base-url", "http://127.0.0.1:8080/v1", "--model-file", "x.gguf",
              "--gpu", "AMD Radeon RX 7900 XTX", "--out", str(fakes.tmp)])
    assert fakes.result()["llama_cpp"] == "b12774-171527522"


def test_cli_non_oom_failure_stops_cascade(fakes, monkeypatch):  # review I-4
    class GlibcServer:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            raise StartFailed("version 'GLIBC_2.38' not found", oom=False)

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(cli, "Server", GlibcServer)
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 2
    files = [d for d in fakes.downloads if d.endswith(".gguf")]
    assert files == ["Qwen3.6-35B-A3B-UD-Q4_K_M.gguf"]  # no fallback downloads
    assert "GLIBC" in fakes.result()["runs"][0]["reason"]


def test_cli_checks_disk_before_fallback(fakes, monkeypatch):  # review I-4
    fakes.start_fails_for("UD-Q4_K_M")
    calls = []

    def disk(plan, cache):
        calls.append([c.candidates[0].file for c in plan if c.candidates])
        if len(calls) > 1:
            raise cli.NotEnoughDisk(17, 3)

    monkeypatch.setattr(cli, "check_disk", disk)
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 0
    run = fakes.result()["runs"][0]
    assert run["fits"] is None and "disk" in run["reason"]
    assert calls[1] == ["Qwen3.6-35B-A3B-UD-IQ4_XS.gguf"]


def test_cli_download_error_keeps_other_results(fakes, monkeypatch):  # review I-5
    def dl(cand, cache):
        if cand.model == "Qwen3.5-9B":
            raise httpx.ConnectError("connection reset")
        return Path("/m") / cand.file

    monkeypatch.setattr(cli, "download_model", dl)
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 0
    runs = fakes.result()["runs"]
    assert runs[0]["fits"] and runs[2]["fits"] is None and "download failed" in runs[2]["reason"]


def test_cli_records_memory_before_load(fakes):  # review I-8
    cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")])
    assert fakes.result()["runs"][0]["vram_used_before_mib"] == 20000


def test_cli_stops_when_no_gpu_device(fakes, monkeypatch, capsys):  # review I-2
    def no_dev(binary, device):
        raise cli.NoDevice("Available devices:\n")
    monkeypatch.setattr(cli, "check_device", no_dev)
    assert cli.main(["--yes", "--out", str(fakes.tmp), "--cache", str(fakes.tmp / "c")]) == 2
    assert not [d for d in fakes.downloads if d.endswith(".gguf")]
