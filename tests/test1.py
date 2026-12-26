import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import Stage1.hardware as hardware  # noqa: E402


def test_gpu_info_without_nvidia_smi(monkeypatch):
    monkeypatch.setattr(hardware.shutil, "which", lambda _: None)
    info = hardware.get_gpu_info()
    assert info["name"] is None and info["vram_total_gb"] is None


def test_gpu_info_parses_nvidia_smi(monkeypatch):
    class Fake:
        stdout = "NVIDIA GeForce RTX 3060 Laptop GPU, 6144, 1024, 5120\n"

    monkeypatch.setattr(hardware.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: Fake())
    info = hardware.get_gpu_info()
    assert info["name"] == "NVIDIA GeForce RTX 3060 Laptop GPU"
    assert info["vram_total_gb"] == pytest.approx(6144 * 1024 * 1024 / 1e9, abs=1e-3)
    assert info["vram_free_gb"] < info["vram_total_gb"]


def test_model_size_from_file(tmp_path):
    f = tmp_path / "fake.gguf"
    f.write_bytes(b"\0" * 2_000_000)
    assert hardware.get_model_size_gb(str(f)) == pytest.approx(0.002)


def test_model_size_by_name_uses_ollama(monkeypatch):
    monkeypatch.setattr(
        hardware, "_ollama_get",
        lambda path: {"models": [{"name": "qwen2.5:1.5b", "size": 986_000_000}]},
    )
    assert hardware.get_model_size_gb("qwen2.5:1.5b") == pytest.approx(0.986)
    with pytest.raises(ValueError):
        hardware.get_model_size_gb("nope:1b")


def test_loaded_model_info(monkeypatch):
    monkeypatch.setattr(
        hardware, "_ollama_get",
        lambda path: {"models": [{"name": "qwen2.5:1.5b", "size": 2_000_000_000, "size_vram": 1_500_000_000}]},
    )
    info = hardware.get_loaded_model_info("qwen2.5:1.5b")
    assert info["on_gpu_fraction"] == pytest.approx(0.75)
    assert hardware.get_loaded_model_info("other") is None


def test_bandwidth_is_positive_or_none():
    bw = hardware.measure_bandwidth_gb_s(size_mb=64, runs=5, warmup=1)
    assert bw is None or bw > 0