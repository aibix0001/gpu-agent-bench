"""Start llama-server fully on the GPU, wait until it answers, and stop exactly that process."""

import platform
import signal
import socket
import subprocess
import time
from pathlib import Path

import httpx

from gpu_agent_bench.detect import _nvidia_smi, parse_nvidia_smi

# Fixed for every measured run. -ngl all with --fit off: the whole model on the GPU, or the start fails.
FLAGS = ["-c", "32768", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--jinja", "-ngl", "all", "--fit", "off"]


OOM_MARKERS = ("out of memory", "failed to allocate", "unable to allocate", "cudamalloc", "outofmemory")


class StartFailed(Exception):
    """llama-server exited or did not get ready; the message is the last useful log line."""

    def __init__(self, message: str, oom: bool = False):
        super().__init__(message)
        self.oom = oom  # True: the model did not fit; a smaller file may


class NoDevice(Exception):
    """The llama.cpp build does not see the GPU: a run would silently use the CPU."""


def server_cmd(binary: Path, model: Path, port: int, device: str | None = None) -> list[str]:
    pin = ["--device", device] if device else []  # a missing GPU backend then fails the start
    return [str(binary), "-m", str(model), "--alias", "m", "--host", "127.0.0.1", "--port", str(port), *pin, *FLAGS]


def check_device(binary: Path, device: str) -> None:
    """Fail early, before any model download, if the build cannot use the GPU (driver, libraries, glibc)."""
    out = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True, timeout=120)
    text = (out.stdout + out.stderr).strip()
    if not any(line.strip().startswith(device + ":") for line in text.splitlines()):
        raise NoDevice(f"llama.cpp does not see {device}. Its output:\n{text[-1500:]}")


def _parent_death_signal() -> None:
    """Linux: the kernel sends SIGTERM to llama-server if the kit dies, even by SIGKILL."""
    import ctypes
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # 1 = PR_SET_PDEATHSIG


def install_signal_handlers() -> None:
    """SIGTERM and SIGHUP (closed terminal, dropped SSH) end the kit like Ctrl-C, so the server is stopped."""
    def handler(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, handler)
    signal.signal(signal.SIGHUP, handler)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def vram_used_mib() -> int | None:
    """GPU memory in use on GPU 0 now; None on Apple Silicon, where it is shared with the system."""
    if platform.system() != "Linux":
        return None
    csv_text = _nvidia_smi()
    return parse_nvidia_smi(csv_text, "linux")[0].vram_used_mib if csv_text else None


def _last_line(log: Path, oom: bool = False) -> str:
    """The line that says why the server stopped. After an out-of-memory error llama.cpp prints a
    stack trace, so there the last line that names the memory problem is the useful one."""
    lines = [ln.strip() for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
    if oom:
        memory = [ln for ln in lines if any(m in ln.lower() for m in OOM_MARKERS)]
        if memory:
            return memory[-1][:300]
    errors = [ln for ln in lines if "error" in ln.lower() or "failed" in ln.lower()]
    return (errors or lines or ["(no output)"])[-1][:300]


class Server:
    def __init__(self, binary: Path, model: Path, log: Path, timeout_s: int = 600, device: str | None = None):
        self.binary, self.model, self.log, self.timeout_s, self.device = binary, model, log, timeout_s, device
        self.port = free_port()
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.proc: subprocess.Popen | None = None
        self.pid: int | None = None
        self.load_s: float | None = None

    def __enter__(self) -> "Server":
        self.log.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with self.log.open("w") as out:
            self.proc = subprocess.Popen(server_cmd(self.binary, self.model, self.port, self.device), stdout=out,
                                         stderr=subprocess.STDOUT, start_new_session=True,
                                         preexec_fn=_parent_death_signal if platform.system() == "Linux" else None)
        self.pid = self.proc.pid
        try:
            self._wait_ready(t0)
        except BaseException:
            self.stop()
            raise
        self.load_s = round(time.perf_counter() - t0, 1)
        return self

    def _wait_ready(self, t0: float) -> None:
        while time.perf_counter() - t0 < self.timeout_s:
            if self.proc.poll() is not None:
                text = self.log.read_text(errors="replace").lower()
                oom = any(m in text for m in OOM_MARKERS)
                raise StartFailed(_last_line(self.log, oom), oom=oom)
            try:
                if httpx.get(self.base_url + "/models", timeout=2, trust_env=False).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise StartFailed(f"not ready after {self.timeout_s} s: {_last_line(self.log)}")

    def stop(self) -> None:
        """SIGTERM to our own process, SIGKILL after 30 s. Never touches other processes."""
        if self.proc is None or self.proc.poll() is not None:
            return
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def __exit__(self, *exc) -> None:
        self.stop()
