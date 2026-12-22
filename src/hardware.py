"""hardware.py: read the facts about this machine that the speed/memory predictions need.

What it gives you (all sizes in decimal GB = 1e9 bytes, same as file sizes and GB/s):
  get_gpu_info()                 GPU name and VRAM (NVIDIA, through nvidia-smi)
  get_model_size_gb(x)           exact size of a model file, or of an Ollama model by name
  get_loaded_model_info(name)    what Ollama currently has loaded (memory used on the GPU)
  measure_bandwidth_gb_s()       memory bandwidth you can actually get, measured with a big copy
  report(model)                  prints everything plus the decode speed limit

Nothing here crashes on a machine without an NVIDIA GPU or without Ollama:
missing facts come back as None, and report() says what is missing.

Usage:
  python src/hardware.py                    # GPU + bandwidth only
  python src/hardware.py qwen2.5:1.5b       # plus model size and speed limit (Ollama running)
  python src/hardware.py path/to/model.gguf
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

OLLAMA_URL = os.environ.get("OLLAMA_HOST_URL", "http://localhost:11434")
MIB_TO_GB = 1024 * 1024 / 1e9  # nvidia-smi reports MiB; convert to decimal GB


# ---------------------------------------------------------------- GPU facts
def get_gpu_info():
    """Return {'name', 'vram_total_gb', 'vram_used_gb', 'vram_free_gb'} for GPU 0.

    All values are None if there is no NVIDIA GPU or nvidia-smi is missing/broken.
    """
    info = {"name": None, "vram_total_gb": None, "vram_used_gb": None, "vram_free_gb": None}
    if shutil.which("nvidia-smi") is None:
        return info
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout
        first_line = out.strip().splitlines()[0]
        # rsplit so a comma inside the GPU name cannot shift the numbers
        name, total, used, free = [p.strip() for p in first_line.rsplit(",", 3)]
        info["name"] = name
        info["vram_total_gb"] = round(float(total) * MIB_TO_GB, 3)
        info["vram_used_gb"] = round(float(used) * MIB_TO_GB, 3)
        info["vram_free_gb"] = round(float(free) * MIB_TO_GB, 3)
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        pass
    return info


# ---------------------------------------------------------------- model facts
def _ollama_get(path):
    """GET a JSON endpoint of the local Ollama server. Raises RuntimeError if unreachable."""
    try:
        with urllib.request.urlopen(OLLAMA_URL + path, timeout=3) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise RuntimeError(f"Ollama is not reachable at {OLLAMA_URL} ({e}). Is `ollama serve` running?")


def _name_matches(candidate, wanted):
    return candidate == wanted or candidate == wanted + ":latest"


def get_model_size_gb(name_or_path):
    """Size of the model in GB (file size on disk, which is what a decode step reads).

    - an existing file path (for example a .gguf)  -> its size
    - anything else                                -> looked up as an Ollama model name
    Raises ValueError if the name is not an installed Ollama model.
    """
    if os.path.isfile(name_or_path):
        return os.path.getsize(name_or_path) / 1e9
    for m in _ollama_get("/api/tags").get("models", []):
        if _name_matches(m.get("name", ""), name_or_path):
            return m["size"] / 1e9
    raise ValueError(f"'{name_or_path}' is not a file and not an installed Ollama model (try `ollama list`).")


def get_loaded_model_info(name):
    """What Ollama has loaded right now for this model, or None if it is not loaded.

    Returns {'size_gb': total memory used, 'vram_gb': part of it on the GPU,
             'on_gpu_fraction': vram/size}. Load it first, e.g. `ollama run <name>`.
    """
    for m in _ollama_get("/api/ps").get("models", []):
        if _name_matches(m.get("name", ""), name):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            return {
                "size_gb": size / 1e9,
                "vram_gb": vram / 1e9,
                "on_gpu_fraction": (vram / size) if size else None,
            }
    return None


# ---------------------------------------------------------------- bandwidth
def measure_bandwidth_gb_s(size_mb=512, runs=20, warmup=3, device=None):
    """Measure memory bandwidth (GB/s) by copying one big buffer to another.

    A copy reads N bytes and writes N bytes, so 2N bytes move per run. The buffer is much bigger
    than any cache, so this measures the main memory (VRAM on a GPU, RAM on a CPU). Returns the
    median over `runs`. Returns None if torch is missing or the device is not available.
    This is the bandwidth you can actually get, usually a bit below the spec-sheet number.
    GPU needs about 2 * size_mb of free VRAM.
    """
    try:
        import torch
    except ImportError:
        return None
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        return None

    n = int(size_mb * 1024 * 1024)
    try:
        src = torch.empty(n, dtype=torch.uint8, device=device)
        dst = torch.empty_like(src)
        src.fill_(1)  # touch every page so we do not time lazy allocation
    except RuntimeError:  # e.g. out of memory
        return None

    def one_copy_seconds():
        if device == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            dst.copy_(src)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / 1e3  # ms -> s
        t0 = time.perf_counter()
        dst.copy_(src)
        return time.perf_counter() - t0

    for _ in range(warmup):
        one_copy_seconds()
    seconds = [one_copy_seconds() for _ in range(runs)]
    bytes_moved = 2 * n
    return bytes_moved / 1e9 / statistics.median(seconds)


# ---------------------------------------------------------------- report
def report(model=None):
    """Print what this machine can do. Returns the facts as a dict (handy for benchmark.csv)."""
    gpu = get_gpu_info()
    facts = {"gpu": gpu, "model_gb": None, "bandwidth_gb_s": None, "decode_limit_tps": None}

    print("== GPU ==")
    if gpu["name"]:
        print(f"{gpu['name']}: {gpu['vram_total_gb']:.2f} GB VRAM, "
              f"{gpu['vram_free_gb']:.2f} GB free, {gpu['vram_used_gb']:.2f} GB used")
    else:
        print("No NVIDIA GPU found (nvidia-smi missing or failed). Bandwidth will be measured on the CPU.")

    print("== Memory bandwidth (measured copy) ==")
    bw = measure_bandwidth_gb_s()
    facts["bandwidth_gb_s"] = bw
    print(f"{bw:.0f} GB/s" if bw else "Could not measure (torch missing, no device, or not enough free memory).")

    if model:
        print("== Model ==")
        try:
            size = get_model_size_gb(model)
            facts["model_gb"] = size
            print(f"{model}: {size:.2f} GB")
        except (ValueError, RuntimeError) as e:
            print(f"Could not get the model size: {e}")
        if facts["model_gb"] and bw:
            # same division as decode_speed_limit_tps in memory_calc.py
            facts["decode_limit_tps"] = bw / facts["model_gb"]
            print(f"Decode speed limit at the measured bandwidth: {facts['decode_limit_tps']:.0f} tokens/s "
                  f"(ceiling: counts only weight reads)")
        try:
            loaded = get_loaded_model_info(model)
            if loaded:
                print(f"Loaded in Ollama: {loaded['size_gb']:.2f} GB total, "
                      f"{loaded['vram_gb']:.2f} GB on the GPU")
        except RuntimeError:
            pass
    return facts


if __name__ == "__main__":
    report(sys.argv[1] if len(sys.argv) > 1 else None)