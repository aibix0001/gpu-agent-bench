import pytest

from gpu_agent_bench.detect import GPU, Unsupported, apple_gpu, detect, normalize_name, parse_nvidia_smi


def test_parse_single_gpu():
    gpu, n = parse_nvidia_smi("NVIDIA GeForce RTX 4080, 16376, 412, 595.71\n", "linux-x64")
    assert gpu == GPU("NVIDIA RTX 4080", 16376, 412, "595.71", "linux-x64") and n == 1


def test_parse_multi_gpu_takes_first():
    gpu, n = parse_nvidia_smi(
        "NVIDIA TITAN RTX, 24576, 5, 580.95\nNVIDIA GeForce RTX 2060 SUPER, 8192, 3, 580.95\n", "linux-x64")
    assert gpu.name == "NVIDIA TITAN RTX" and n == 2


def test_normalize_drops_geforce():
    assert normalize_name("NVIDIA GeForce RTX 2060 SUPER") == "NVIDIA RTX 2060 SUPER"
    assert normalize_name("NVIDIA DGX Spark") == "NVIDIA DGX Spark"


def test_apple_default_limit_small():  # <= 36 GB: two thirds
    gpu = apple_gpu("Apple M4", 16 * 1024**3, 0)
    assert gpu.name == "Apple M4 (16 GB)" and gpu.vram_total_mib == 10922 and gpu.vram_used_mib is None
    assert gpu.platform == "macos-arm64"


def test_apple_default_limit_large():  # > 36 GB: three quarters
    assert apple_gpu("Apple M4 Max", 64 * 1024**3, 0).vram_total_mib == 49152


def test_apple_explicit_wired_limit():
    assert apple_gpu("Apple M4", 16 * 1024**3, 12288).vram_total_mib == 12288


def test_unsupported_platform(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Windows")
    with pytest.raises(Unsupported, match="howto/linux-intel-amd.md"):
        detect()


def test_multi_gpu_pins_gpu0(monkeypatch, capsys):  # Review Focus 1
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setattr("gpu_agent_bench.detect._nvidia_smi",
                        lambda: "NVIDIA TITAN RTX, 24576, 5, 580.95\nNVIDIA GeForce RTX 2060 SUPER, 8192, 3, 580.95\n")
    gpu = detect()
    import os
    assert gpu.name == "NVIDIA TITAN RTX" and os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert "only GPU 0" in capsys.readouterr().out


def test_linux_without_nvidia_is_unsupported(monkeypatch):
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("gpu_agent_bench.detect._nvidia_smi", lambda: None)
    with pytest.raises(Unsupported, match="howto/linux-intel-amd.md"):
        detect()


def test_unified_memory_uses_meminfo():  # DGX Spark / RTX SPARK: nvidia-smi has no memory figures
    meminfo = "MemTotal:       127535184 kB\nMemFree:         1000000 kB\nMemAvailable:   100000000 kB\n"
    gpu, n = parse_nvidia_smi("NVIDIA GB10, [N/A], [N/A], 580.95.05\n", "linux-arm64", meminfo=meminfo)
    assert gpu.vram_total_mib == 127535184 // 1024
    assert gpu.vram_used_mib == (127535184 - 100000000) // 1024


def test_multi_gpu_uses_pci_bus_order(monkeypatch):  # review I-1: nvidia-smi row 0 == CUDA device 0
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setattr("gpu_agent_bench.detect._nvidia_smi",
                        lambda: "NVIDIA GeForce RTX 3060, 12288, 5, 580.95, 8.6\nNVIDIA GeForce RTX 4090, 24564, 3, 580.95, 8.9\n")
    detect()
    import os
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_parse_compute_capability():  # review I-3
    gpu, _ = parse_nvidia_smi("Tesla P40, 24576, 0, 580.95, 6.1\n", "linux-x64")
    assert gpu.compute_cap == 6.1
