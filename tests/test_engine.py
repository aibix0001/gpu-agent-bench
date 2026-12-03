from pathlib import Path

import httpx
import pytest

from conftest import alive
from gpu_agent_bench import engine
from gpu_agent_bench.engine import NoDevice, Server, StartFailed, check_device, free_port, server_cmd, vram_used_mib


def test_cmd_has_fixed_flags():
    cmd = server_cmd(Path("/b/llama-server"), Path("/m.gguf"), 9000)
    s = " ".join(cmd)
    for f in ["-ngl all", "--fit off", "-ctk q8_0", "-ctv q8_0", "-c 32768", "-fa on", "--jinja",
              "--host 127.0.0.1", "--port 9000", "--alias m", "-m /m.gguf"]:
        assert f in s
    assert "--n-cpu-moe" not in s and "-ot" not in cmd


def test_free_port_is_bindable():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", free_port()))


def test_start_and_stop(fake_server, tmp_path):
    with Server(fake_server, Path("m.gguf"), tmp_path / "log") as s:
        pid = s.pid
        assert s.base_url == f"http://127.0.0.1:{s.port}/v1"
        assert httpx.get(s.base_url + "/models").status_code == 200
        assert s.load_s >= 0
    assert not alive(pid)


def test_start_failed_reports_log(fake_failing_server, tmp_path):
    with pytest.raises(StartFailed, match="failed to allocate"):
        with Server(fake_failing_server, Path("m.gguf"), tmp_path / "log"):
            pass


def test_ctrl_c_stops_server(fake_server, tmp_path):  # Review Focus 3
    with pytest.raises(KeyboardInterrupt):
        with Server(fake_server, Path("m.gguf"), tmp_path / "log") as s:
            pid = s.pid
            raise KeyboardInterrupt
    assert not alive(pid)


def test_timeout_stops_server(tmp_path):
    hang = tmp_path / "llama-server"
    hang.write_text("#!/bin/sh\nsleep 60\n")
    hang.chmod(0o755)
    with pytest.raises(StartFailed, match="not ready"):
        with Server(hang, Path("m.gguf"), tmp_path / "log", timeout_s=1):
            pass


def test_vram_used_nvidia(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr(engine, "_nvidia_smi", lambda: "NVIDIA GeForce RTX 4080, 16376, 15241, 595.71\n")
    assert vram_used_mib() == 15241


def test_vram_used_mac(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Darwin")
    assert vram_used_mib() is None


def test_ready_check_ignores_proxy_settings(fake_server, tmp_path, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # a proxy must not see local requests
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    with Server(fake_server, Path("m.gguf"), tmp_path / "log", timeout_s=5) as s:
        assert s.load_s is not None


def test_cmd_pins_the_device():  # review I-2: a missing GPU backend must fail the start, not run on the CPU
    cmd = server_cmd(Path("/b/llama-server"), Path("/m.gguf"), 9000, "CUDA0")
    assert cmd[cmd.index("--device") + 1] == "CUDA0"


def _lister(tmp_path, out):
    p = tmp_path / "llama-server"
    p.write_text(f"#!/bin/sh\nprintf '{out}'\n")
    p.chmod(0o755)
    return p


def test_check_device_ok(tmp_path):
    check_device(_lister(tmp_path, "Available devices:\\n  CUDA0: NVIDIA RTX 4090 (24564 MiB, 24000 MiB free)\\n"), "CUDA0")


def test_check_device_missing(tmp_path):  # e.g. CUDA_VISIBLE_DEVICES="" or a broken libcuda
    with pytest.raises(NoDevice, match="Available devices"):
        check_device(_lister(tmp_path, "Available devices:\\n"), "CUDA0")


def test_start_failed_tells_oom_from_other_errors(fake_failing_server, tmp_path):  # review I-4
    with pytest.raises(StartFailed) as e:
        with Server(fake_failing_server, Path("m.gguf"), tmp_path / "log"):
            pass
    assert e.value.oom
    other = tmp_path / "llama-server-glibc"
    other.write_text("#!/bin/sh\necho \"llama-server: /lib/libc.so.6: version 'GLIBC_2.38' not found\"\nexit 1\n")
    other.chmod(0o755)
    with pytest.raises(StartFailed) as e:
        with Server(other, Path("m.gguf"), tmp_path / "log2"):
            pass
    assert not e.value.oom and "GLIBC" in str(e.value)


DRIVER = '''
import sys, time
sys.path.insert(0, {src!r})
from pathlib import Path
from gpu_agent_bench.engine import Server, install_signal_handlers
install_signal_handlers()
with Server(Path({binary!r}), Path("m.gguf"), Path({log!r})) as s:
    print(s.pid, flush=True)
    time.sleep(60)
'''


def _driver(fake_server, tmp_path):
    import subprocess, sys
    src = str(Path(__file__).parents[1] / "src")
    code = DRIVER.format(src=src, binary=str(fake_server), log=str(tmp_path / "log"))
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    return p, int(p.stdout.readline())


@pytest.mark.parametrize("sig", ["SIGTERM", "SIGHUP"])
def test_signal_to_kit_stops_server(fake_server, tmp_path, sig):  # review I-7
    import signal, time
    p, child = _driver(fake_server, tmp_path)
    p.send_signal(getattr(signal, sig))
    p.wait(40)
    time.sleep(0.2)
    assert not alive(child)


def test_killed_kit_takes_server_down(fake_server, tmp_path):  # review I-7: parent-death signal (Linux)
    import time
    p, child = _driver(fake_server, tmp_path)
    p.kill()
    p.wait()
    for _ in range(50):
        if not alive(child):
            break
        time.sleep(0.1)
    assert not alive(child)


def test_out_of_memory_reason_is_the_memory_line(tmp_path):
    # llama.cpp prints a stack trace after the error; the reason must not be a stack frame
    from gpu_agent_bench.engine import _last_line
    log = tmp_path / "s.log"
    log.write_text("ggml-cuda.cu:119: CUDA error\n0.00.099 E CUDA error: out of memory\n"
                   "#3  0x0000 in ggml_cuda_error(char const*) () from libggml-cuda.so\n")
    assert _last_line(log, oom=True) == "0.00.099 E CUDA error: out of memory"
    assert "ggml_cuda_error" in _last_line(log)
