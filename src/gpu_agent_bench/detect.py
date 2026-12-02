"""Find the GPU to measure: an NVIDIA card on Linux (also WSL2) or Apple Silicon on macOS."""

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass

HOWTO = "howto/linux-intel-amd.md"
NVIDIA_SMI = ("nvidia-smi", "/usr/lib/wsl/lib/nvidia-smi")  # the second is where WSL2 puts it
QUERY = ["--query-gpu=name,memory.total,memory.used,driver_version,compute_cap", "--format=csv,noheader,nounits"]


class Unsupported(Exception):
    """This machine has no GPU the kit can measure automatically."""


@dataclass(frozen=True)
class GPU:
    name: str
    vram_total_mib: int
    vram_used_mib: int | None  # None on Apple Silicon: memory is shared with the system
    driver: str | None
    platform: str  # "linux-x64", "linux-arm64" or "macos-arm64"
    compute_cap: float | None = None  # NVIDIA only, e.g. 8.9; CUDA 13 builds need 7.5 or newer


def normalize_name(raw: str) -> str:
    """'NVIDIA GeForce RTX 4080' -> 'NVIDIA RTX 4080'."""
    return " ".join(w for w in raw.split() if w != "GeForce")


def _meminfo_mib(meminfo: str) -> tuple[int, int]:
    """Total and in-use system memory in MiB from /proc/meminfo text."""
    kb = {line.split(":")[0]: int(line.split()[1]) for line in meminfo.splitlines() if ":" in line}
    return kb["MemTotal"] // 1024, (kb["MemTotal"] - kb["MemAvailable"]) // 1024


def parse_nvidia_smi(csv_text: str, platform: str, meminfo: str | None = None) -> tuple[GPU, int]:
    """GPU 0 from nvidia-smi's CSV output, and how many GPUs it listed.

    GPUs with unified memory (GB10 in DGX Spark and RTX SPARK) report no memory figures ("[N/A]");
    their GPU memory is the system memory, read from /proc/meminfo.
    """
    rows = [[c.strip() for c in line.split(",")] for line in csv_text.strip().splitlines() if line.strip()]
    name, total, used, driver = rows[0][:4]
    cap = float(rows[0][4]) if len(rows[0]) > 4 and rows[0][4].replace(".", "").isdigit() else None
    if not total.isdigit():
        if meminfo is None:
            with open("/proc/meminfo") as f:
                meminfo = f.read()
        total_mib, used_mib = _meminfo_mib(meminfo)
    else:
        total_mib, used_mib = int(total), int(used)
    return GPU(normalize_name(name), total_mib, used_mib, driver, platform, cap), len(rows)


def apple_gpu(chip: str, mem_bytes: int, wired_limit_mb: int) -> GPU:
    """Apple Silicon: the GPU may use at most the wired limit, by default 2/3 (<= 36 GB) or 3/4 of memory."""
    mem_mib = mem_bytes // 1024**2
    if wired_limit_mb:
        limit = wired_limit_mb
    else:
        limit = mem_mib * 2 // 3 if mem_bytes <= 36 * 1024**3 else mem_mib * 3 // 4
    return GPU(f"{chip} ({round(mem_bytes / 1024**3)} GB)", limit, None, None, "macos-arm64")


def _nvidia_smi() -> str | None:
    for exe in NVIDIA_SMI:
        path = shutil.which(exe) or (exe if os.path.isfile(exe) else None)
        if path:
            out = subprocess.run([path, *QUERY], capture_output=True, text=True)
            if out.returncode == 0 and out.stdout.strip():
                return out.stdout
    return None


def _sysctl(key: str) -> str:
    return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()


def detect() -> GPU:
    system = platform.system()
    if system == "Darwin" and platform.machine() == "arm64":
        return apple_gpu(_sysctl("machdep.cpu.brand_string"), int(_sysctl("hw.memsize")),
                         int(_sysctl("iogpu.wired_limit_mb") or 0))
    if system == "Linux":
        csv_text = _nvidia_smi()
        if csv_text:
            arch = "linux-arm64" if platform.machine() in ("aarch64", "arm64") else "linux-x64"
            gpu, count = parse_nvidia_smi(csv_text, arch)
            # CUDA numbers GPUs fastest first unless told otherwise; nvidia-smi uses PCI bus order
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            if count > 1:
                os.environ["CUDA_VISIBLE_DEVICES"] = "0"
                print(f"{count} GPUs found: only GPU 0 ({gpu.name}) is measured.")
            return gpu
    raise Unsupported(f"No NVIDIA GPU on Linux and no Apple Silicon Mac found. "
                      f"For Intel or AMD GPUs see {HOWTO}.")
