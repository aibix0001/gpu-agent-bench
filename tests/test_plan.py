import hashlib
from pathlib import Path

import pytest

from gpu_agent_bench import plan as plan_mod
from gpu_agent_bench.detect import GPU
from gpu_agent_bench.plan import Candidate, NotEnoughDisk, check_disk, download_model, load_models, make_plan

M = load_models()


def nv(total, used):
    return GPU("NVIDIA X", total, used, "595.71", "linux-x64")


def apple(limit):
    return GPU("Apple M4 (16 GB)", limit, None, None, "macos-arm64")


def choice(p, model):
    return next(c for c in p if c.model == model)


def first(p, model):
    return choice(p, model).candidates[0]


def test_4090_gets_35b_q4():
    assert first(make_plan(nv(24564, 300), M), "Qwen3.6-35B-A3B").file.endswith("UD-Q4_K_M.gguf")


def test_4080_gets_iq3():
    assert first(make_plan(nv(16376, 400), M), "Qwen3.6-35B-A3B").file.endswith("UD-IQ3_S.gguf")


def test_4080_no_27b():
    assert choice(make_plan(nv(16376, 400), M), "Qwen3.8-27B").candidates == []


def test_8gb_only_reference():
    assert [c.model for c in make_plan(nv(8192, 300), M) if c.candidates] == ["Qwen3.5-9B"]


def test_apple_uses_limit():
    assert choice(make_plan(apple(10922), M), "Qwen3.5-9B").candidates


def test_candidates_keep_order():
    files = [c.file for c in choice(make_plan(nv(81920, 0), M), "Qwen3.6-35B-A3B").candidates]
    assert [f.split("-UD-")[1] for f in files] == ["Q4_K_M.gguf", "IQ4_XS.gguf", "IQ3_S.gguf"]


def test_disk_short(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.disk_usage", lambda p: (0, 0, 10 * 1024**3))
    with pytest.raises(NotEnoughDisk) as e:
        check_disk(make_plan(nv(24564, 300), M), tmp_path)
    assert e.value.free_gb == 10 and e.value.need_gb > 40


def test_disk_counts_cached_files(tmp_path, monkeypatch):
    p = make_plan(nv(8192, 300), M)  # only the 9B, 5.7 GB
    (tmp_path / "models").mkdir()
    cand = first(p, "Qwen3.5-9B")
    with open(tmp_path / "models" / cand.file, "wb") as f:  # already downloaded (sparse file of the right size)
        f.truncate(cand.size_bytes)
    monkeypatch.setattr("shutil.disk_usage", lambda p: (0, 0, 1 * 1024**3))
    check_disk(p, tmp_path)  # nothing left to download: no error


def test_download_model_verifies(tmp_path, monkeypatch):
    data = b"gguf"
    cand = Candidate("m", "org/repo", "m.gguf", hashlib.sha256(data).hexdigest(), len(data), 1, 4.5)
    urls = []
    monkeypatch.setattr(plan_mod, "_download", lambda url, dest: (urls.append(url), dest.write_bytes(data)))
    path = download_model(cand, tmp_path)
    assert path == tmp_path / "models" / "m.gguf" and path.read_bytes() == data
    assert urls == ["https://huggingface.co/org/repo/resolve/main/m.gguf"]
    assert download_model(cand, tmp_path) == path and len(urls) == 1


def test_download_model_bad_hash_leaves_nothing(tmp_path, monkeypatch):
    cand = Candidate("m", "org/repo", "m.gguf", "0" * 64, 4, 1, 4.5)
    monkeypatch.setattr(plan_mod, "_download", lambda url, dest: dest.write_bytes(b"gguf"))
    with pytest.raises(ValueError, match="SHA-256"):
        download_model(cand, tmp_path)
    assert not (tmp_path / "models" / "m.gguf").exists()


def test_16gb_with_desktop_still_gets_35b():  # review I-8: need_mib is the load's own use, not host total
    assert first(make_plan(nv(16376, 1200), M), "Qwen3.6-35B-A3B").file.endswith("UD-IQ3_S.gguf")


def test_download_shows_progress_and_resumes(tmp_path, monkeypatch, capsys):  # review I-6
    import httpx
    data = b"0123456789" * 1000
    seen = []

    def handler(request):
        seen.append(request.headers.get("range"))
        start = int(request.headers["range"].split("=")[1].rstrip("-")) if "range" in request.headers else 0
        return httpx.Response(206 if start else 200, content=data[start:],
                              headers={"content-length": str(len(data) - start)})

    monkeypatch.setattr("gpu_agent_bench.release._TRANSPORT", httpx.MockTransport(handler))
    cand = Candidate("m", "org/repo", "m.gguf", hashlib.sha256(data).hexdigest(), len(data), 1, 4.5)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.partial").write_bytes(data[:4000])  # left by an interrupted run
    path = download_model(cand, tmp_path)
    assert path.read_bytes() == data and seen == ["bytes=4000-"]
    assert "m.gguf" in capsys.readouterr().out
