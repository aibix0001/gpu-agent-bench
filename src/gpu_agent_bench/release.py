"""The pinned llama.cpp release: pick the archives for this GPU, download, verify, unpack."""

import hashlib
import json
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from gpu_agent_bench.detect import GPU

RELEASES = Path(__file__).parents[2] / "releases.json"
_TRANSPORT = None  # tests swap in an httpx.MockTransport


class DriverTooOld(Exception):
    def __init__(self, driver: str, minimum: str):
        super().__init__(f"NVIDIA driver {driver} is too old: the pinned llama.cpp build needs at least {minimum}.")
        self.minimum = minimum


@dataclass(frozen=True)
class File:
    name: str
    url: str
    sha256: str


@dataclass(frozen=True)
class Asset:
    tag: str
    backend: str  # "cuda-13", "cuda-12.8" or "metal"
    files: tuple[File, ...]  # CUDA builds: the binaries and the CUDA runtime libraries


def load_releases(path: Path = RELEASES) -> dict:
    return json.loads(path.read_text())


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def pick_asset(gpu: GPU, releases: dict) -> Asset:
    """The first asset of the platform (newest CUDA first) whose minimum driver this GPU's driver meets."""
    options = releases["assets"][gpu.platform]
    for opt in options:
        if opt.get("min_compute_cap") and gpu.compute_cap is not None and gpu.compute_cap < opt["min_compute_cap"]:
            continue  # the CUDA 13 build lacks compiled kernels for Turing and older (found on TITAN RTX, #42)
        if opt["min_driver"] is None or _version(gpu.driver) >= _version(opt["min_driver"]):
            return Asset(releases["tag"], opt["backend"], tuple(File(**f) for f in opt["files"]))
    raise DriverTooOld(gpu.driver, min(options, key=lambda o: _version(o["min_driver"]))["min_driver"])


def _download(url: str, dest: Path) -> None:
    """Download with a progress line; continues a partial file left by an interrupted run."""
    have = dest.stat().st_size if dest.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    name = url.rsplit("/", 1)[-1]
    with httpx.Client(transport=_TRANSPORT, follow_redirects=True, timeout=60) as client:
        with client.stream("GET", url, headers=headers) as r:
            r.raise_for_status()
            if r.status_code != 206:  # the server sent the whole file
                have = 0
            total = have + int(r.headers.get("content-length", 0))
            done, shown = have, 0.0
            with dest.open("ab" if have else "wb") as f:
                for chunk in r.iter_bytes(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if time.monotonic() - shown > 2 or done == total:
                        shown = time.monotonic()
                        pct = f" {100 * done // total}%" if total else ""
                        print(f"\r  {name}: {done / 1e9:.2f} of {total / 1e9:.2f} GB{pct}", end="", flush=True)
    print()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unpack(archive: Path, into: Path) -> None:
    """Unpack all files flat into one directory, so the binary finds its libraries next to it."""
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            if m.name.startswith("/") or ".." in Path(m.name).parts:
                raise ValueError(f"unsafe path in {archive.name}: {m.name}")
            if m.issym() and "/" in m.linkname:  # library links point to a sibling file only
                raise ValueError(f"unsafe link in {archive.name}: {m.name} -> {m.linkname}")
            if m.isfile() or m.issym():
                m.name = Path(m.name).name
                t.extract(m, into, filter="data" if m.isfile() else "fully_trusted")


def fetch(asset: Asset, cache: Path) -> Path:
    """Path of llama-server for this asset; downloads and verifies it once, then reuses the copy."""
    target = cache / asset.tag / asset.backend
    server = target / "llama-server"
    if server.exists():
        return server
    work = cache / asset.tag / f".{asset.backend}.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        for f in asset.files:
            archive = work / f.name
            _download(f.url, archive)
            if sha256(archive) != f.sha256:
                raise ValueError(f"SHA-256 of {f.name} does not match the pinned value; download again.")
            _unpack(archive, work)
            archive.unlink()
        (work / "llama-server").chmod(0o755)
        work.rename(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return server
