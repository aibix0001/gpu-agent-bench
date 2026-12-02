"""The result file: what was measured, with nothing that identifies the machine or its owner."""

import getpass
import json
import os
import re
import socket
from datetime import date
from pathlib import Path

from gpu_agent_bench import __version__
from gpu_agent_bench.detect import GPU
from gpu_agent_bench.release import Asset

IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def gpu_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def scrub(text: str) -> str:
    """Home directory -> ~, IPv4 addresses -> <ip>, host and user name -> <host>, <user>."""
    home = os.path.expanduser("~")
    if home and home != "/":
        text = text.replace(home, "~")
    text = IPV4.sub("<ip>", text)
    for value, mark in ((socket.gethostname(), "<host>"), (getpass.getuser(), "<user>")):
        if value:
            text = re.sub(rf"\b{re.escape(value)}\b", mark, text)
    return text


def _scrub_all(value):
    if isinstance(value, str):
        return scrub(value)
    if isinstance(value, dict):
        return {k: _scrub_all(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub_all(v) for v in value]
    return value


def build_result(gpu: GPU, asset: Asset, runs: list[dict]) -> dict:
    return _scrub_all({"kit_version": __version__, "gpu": gpu.name, "vram_total_mib": gpu.vram_total_mib,
                       "driver": gpu.driver, "backend": asset.backend, "llama_cpp": asset.tag, "runs": runs})


def write_result(result: dict, out_dir: Path, today: date) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"bench-result-{gpu_slug(result['gpu'])}-{today.isoformat()}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    return path
