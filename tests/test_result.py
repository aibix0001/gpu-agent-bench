import json
from datetime import date

from gpu_agent_bench.detect import GPU
from gpu_agent_bench.release import Asset, File
from gpu_agent_bench.result import build_result, gpu_slug, scrub, write_result

GPU_4080 = GPU("NVIDIA RTX 4080", 16376, 400, "595.71", "linux-x64")
ASSET = Asset("b12774", "cuda-13", (File("a.tar.gz", "u", "0" * 64),))
RUN = {"model": "Qwen3.6-35B-A3B", "file": "Qwen3.6-35B-A3B-UD-IQ3_S.gguf", "fits": True, "decode_tps": 157.0}


def test_slug():
    assert gpu_slug("NVIDIA RTX 4080") == "nvidia-rtx-4080"
    assert gpu_slug("Apple M4 (16 GB)") == "apple-m4-16-gb"


def test_scrub(monkeypatch):  # Review Focus 5
    monkeypatch.setattr("socket.gethostname", lambda: "box7")
    monkeypatch.setattr("getpass.getuser", lambda: "ann")
    monkeypatch.setenv("HOME", "/home/ann")
    assert scrub("open /home/ann/.cache/x on box7 via 10.0.0.5") == "open ~/.cache/x on <host> via <ip>"
    assert scrub("user ann ran planning") == "user <user> ran planning"  # whole words only


def test_result_has_no_personal_keys():
    r = build_result(GPU_4080, ASSET, [RUN])
    assert set(r) == {"kit_version", "gpu", "vram_total_mib", "driver", "backend", "llama_cpp", "runs"}
    assert r["gpu"] == "NVIDIA RTX 4080" and r["llama_cpp"] == "b12774" and r["backend"] == "cuda-13"


def test_result_scrubs_nested_strings(monkeypatch):
    monkeypatch.setenv("HOME", "/home/ann")
    run = {"model": "x", "fits": False, "reason": "cannot open /home/ann/.cache/m.gguf",
           "checks": {"chat": {"ok": False, "detail": "ConnectError at /home/ann/x"}}}
    r = build_result(GPU_4080, ASSET, [run])
    assert "/home/ann" not in json.dumps(r)


def test_file_name(tmp_path):
    p = write_result({"gpu": "NVIDIA RTX 4080"}, tmp_path, date(2026, 12, 2))
    assert p.name == "bench-result-nvidia-rtx-4080-2026-12-02.json"
    assert json.loads(p.read_text()) == {"gpu": "NVIDIA RTX 4080"}
