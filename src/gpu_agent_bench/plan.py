"""Which model files fit fully on this GPU, whether the disk has room, and their download."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from gpu_agent_bench.detect import GPU
from gpu_agent_bench.release import _download, sha256

MODELS = Path(__file__).parents[2] / "models.json"
HF = "https://huggingface.co/{repo}/resolve/main/{file}"


class NotEnoughDisk(Exception):
    def __init__(self, need_gb: int, free_gb: int):
        super().__init__(f"The planned downloads need {need_gb} GB, but only {free_gb} GB are free.")
        self.need_gb, self.free_gb = need_gb, free_gb


@dataclass(frozen=True)
class Candidate:
    model: str
    repo: str
    file: str
    sha256: str
    size_bytes: int
    need_mib: int
    bits: float


@dataclass(frozen=True)
class Choice:
    model: str
    candidates: list[Candidate]  # all that fit, in order of preference; empty = does not fit


def load_models(path: Path = MODELS) -> list[dict]:
    return json.loads(path.read_text())["models"]


def make_plan(gpu: GPU, models: list[dict], margin_mib: int = 512) -> list[Choice]:
    free = gpu.vram_total_mib - (gpu.vram_used_mib or 0)
    plan = []
    for m in models:
        fits = [Candidate(m["model"], m["repo"], c["file"], c["sha256"], c["size_bytes"], c["need_mib"], c["bits"])
                for c in m["candidates"] if c["need_mib"] + margin_mib <= free]
        plan.append(Choice(m["model"], fits))
    return plan


def _cached(cand: Candidate, cache: Path) -> Path | None:
    path = cache / "models" / cand.file
    return path if path.exists() and path.stat().st_size == cand.size_bytes else None


def check_disk(plan: list[Choice], cache: Path) -> None:
    """Room for the first candidate of every model that fits, minus what is already downloaded."""
    need = sum(c.candidates[0].size_bytes for c in plan if c.candidates and not _cached(c.candidates[0], cache))
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache)[2]
    if need > free:
        raise NotEnoughDisk(-(-need // 1024**3), free // 1024**3)


def download_model(cand: Candidate, cache: Path) -> Path:
    """The model file in the cache; downloaded and verified once, reused when its size matches."""
    path = _cached(cand, cache)
    if path:
        return path
    path = cache / "models" / cand.file
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")  # kept if interrupted: the next run continues it
    _download(HF.format(repo=cand.repo, file=cand.file), partial)
    print(f"  checking {cand.file} ...", flush=True)
    if sha256(partial) != cand.sha256:
        partial.unlink()
        raise ValueError(f"SHA-256 of {cand.file} does not match the pinned value; download again.")
    partial.rename(path)
    return path
