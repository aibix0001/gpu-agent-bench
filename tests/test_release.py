import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from gpu_agent_bench import release
from gpu_agent_bench.detect import GPU
from gpu_agent_bench.release import Asset, DriverTooOld, File, fetch, pick_asset

REL = json.loads((Path(__file__).parents[1] / "releases.json").read_text())


def gpu(platform, driver):
    return GPU("NVIDIA RTX 4080", 16376, 400, driver, platform)


def test_new_driver_prefers_cuda13():
    a = pick_asset(gpu("linux-x64", "595.71"), REL)
    assert a.backend == "cuda-13" and a.tag == "b12774" and len(a.files) == 2


def test_570_driver_gets_cuda128():
    assert pick_asset(gpu("linux-x64", "570.133.07"), REL).backend == "cuda-12.8"


def test_arm64_needs_cuda13():
    with pytest.raises(DriverTooOld) as e:
        pick_asset(gpu("linux-arm64", "575.10"), REL)
    assert e.value.minimum == "580.65"


def test_old_driver_x64():  # Review Focus 2: names the lowest driver that would work
    with pytest.raises(DriverTooOld) as e:
        pick_asset(gpu("linux-x64", "550.54.15"), REL)
    assert e.value.minimum == "570.26"


def test_mac_metal():
    assert pick_asset(gpu("macos-arm64", None), REL).backend == "metal"


def _tarball(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def served(monkeypatch):
    """Replace the HTTP download with in-memory files; records which URLs were fetched."""
    blobs, fetched = {}, []

    def fake_download(url, dest):
        fetched.append(url)
        dest.write_bytes(blobs[url])

    monkeypatch.setattr(release, "_download", fake_download)
    return blobs, fetched


def test_fetch_extracts_and_reuses(tmp_path, served):
    blobs, fetched = served
    main = _tarball({"llama-b1/llama-server": b"#!/bin/sh\n", "llama-b1/libllama.so": b"x"})
    rt = _tarball({"cudart-b1/libcudart.so.13": b"y"})
    blobs.update({"u/main": main, "u/rt": rt})
    asset = Asset("b1", "cuda-13", (File("main.tar.gz", "u/main", hashlib.sha256(main).hexdigest()),
                                    File("rt.tar.gz", "u/rt", hashlib.sha256(rt).hexdigest())))
    server = fetch(asset, tmp_path)
    assert server.name == "llama-server" and server.stat().st_mode & 0o111
    assert (server.parent / "libcudart.so.13").exists()  # runtime libraries next to the binary
    assert fetch(asset, tmp_path) == server and len(fetched) == 2  # second call downloads nothing


def test_fetch_rejects_bad_checksum(tmp_path, served):
    blobs, _ = served
    blobs["u/main"] = b"x"
    with pytest.raises(ValueError, match="SHA-256"):
        fetch(Asset("b1", "metal", (File("main.tar.gz", "u/main", "0" * 64),)), tmp_path)
    assert not any(tmp_path.rglob("llama-server"))


def test_fetch_refuses_path_traversal(tmp_path, served):
    blobs, _ = served
    evil = _tarball({"../evil": b"x"})
    blobs["u/e"] = evil
    with pytest.raises(ValueError, match="unsafe"):
        fetch(Asset("b1", "metal", (File("e.tar.gz", "u/e", hashlib.sha256(evil).hexdigest()),)), tmp_path)


def test_fetch_refuses_link_out_of_dir(tmp_path, served):
    blobs, _ = served
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        info = tarfile.TarInfo("d/libx.so")
        info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
        t.addfile(info)
    blobs["u/l"] = buf.getvalue()
    with pytest.raises(ValueError, match="unsafe link"):
        fetch(Asset("b1", "metal", (File("l.tar.gz", "u/l", hashlib.sha256(buf.getvalue()).hexdigest()),)), tmp_path)


def test_pascal_with_580_gets_cuda128():  # review I-3: CUDA 13 dropped compute capability < 7.5
    p40 = GPU("Tesla P40", 24576, 0, "580.95", "linux-x64", 6.1)
    assert pick_asset(p40, REL).backend == "cuda-12.8"


def test_turing_gets_cuda128():  # found on TITAN RTX and RTX 2060 SUPER (sm_75), driver 580/595:
    # the CUDA 13.5 build has PTX only for some kernels on sm_75; that driver cannot JIT 13.5 PTX
    titan = GPU("NVIDIA TITAN RTX", 24576, 1, "595.71.05", "linux-x64", 7.5)
    assert pick_asset(titan, REL).backend == "cuda-12.8"
