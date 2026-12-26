# memory_calc.py: memory estimates for small LLMs (Qwen2.5-1.5B layout)

import requests
import sys
import statistics
import sys
import time


GB = 1_000_000_000

def fetch_metadata(model_name, ollama_host="http://localhost:11434"):
    """Return layers, query heads, KV heads, hidden size and head_dim for an Ollama model."""
    r = requests.post(f"{ollama_host}/api/show",
                      json={"model": model_name, "verbose": True}, timeout=10)
    r.raise_for_status()
    data = r.json()
    info = data["model_info"]
    details = data.get("details", {}) 
    arch = info.get("general.architecture")          # e.g. "llama" or "qwen2"
    get = lambda name: info.get(f"{arch}.{name}")    # keys are prefixed by the architecture

    layers = get("block_count")
    heads = get("attention.head_count")
    kv_heads = get("attention.head_count_kv")
    hidden = get("embedding_length")
    head_dim = get("attention.key_length")
    context_length = get("context_length")
    params = info.get("general.parameter_count")     # exact count
    quantization = details.get("quantization_level") 

    # fallbacks when a value is missing
    if kv_heads is None:                  # no separate KV heads: plain multi-head attention
        kv_heads = heads
    if head_dim is None and hidden and heads:
        head_dim = hidden // heads        # the usual rule

    result = {"architecture": arch, "params": params, "quantization": quantization,
              "context_length": context_length, "layers": layers, "heads": heads,
              "kv_heads": kv_heads, "hidden": hidden, "head_dim": head_dim}
    missing = [k for k, v in result.items() if v is None]
    if missing:
        raise ValueError(f"{model_name}: could not find {missing} in model_info")
    return result

def weight_memory_gb(params, bytes_per_param):
    return params * bytes_per_param / GB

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

def decode_speed_limit_tps(bandwidth_gb_s, model_gb):
    """Ceiling on decode tokens/s: every token reads all the weights once."""
    return bandwidth_gb_s / model_gb


def effective_bits_per_param(file_gb, params):
    return file_gb * GB * 8 / params


def kv_bytes_per_token(bytes_per_number, kv_heads, head_dim , layers):
    k_and_v = 2
    numbers_per_layer = k_and_v * kv_heads * head_dim
    return numbers_per_layer * layers * bytes_per_number

def kv_cache_gb(tokens, batch, bytes_per_number, kv_heads, head_dim, layers):
    return kv_bytes_per_token(bytes_per_number, kv_heads, head_dim, layers) * tokens * batch / GB

def report(model_name, meta, file_gb, loaded_gb=None, ctx=4096, batch=1, bytes_per_number=2, bandwidth_gb_s=None):
    params = meta["params"]
    cache = kv_cache_gb(ctx, batch, bytes_per_number,
                        meta["kv_heads"], meta["head_dim"], meta["layers"])
    print(f"--- {model_name}: {meta['architecture']}, {params / GB:.2f}B params, {meta['quantization']} ---")
    print(f"layers {meta['layers']}, heads {meta['heads']}, KV heads {meta['kv_heads']}, head_dim {meta['head_dim']}")
    print(f"pure 4-bit weights (0.5 bytes/param): {weight_memory_gb(params, 0.5):.2f} GB")
    print(f"file on disk: {file_gb:.2f} GB "
          f"({effective_bits_per_param(file_gb, params):.2f} effective bits per parameter)")
    print(f"KV cache at {ctx} tokens, batch {batch}: {cache:.3f} GB")
    predicted = file_gb + cache
    print(f"predicted without overhead (file + KV cache): {predicted:.2f} GB")
    
    if loaded_gb is not None:
        print(f"loaded: {loaded_gb:.2f} GB, overhead left unexplained: {loaded_gb - predicted:.2f} GB")
    
    else:
        print("loaded: model is not loaded in Ollama (run it first to compare)")
    
    if bandwidth_gb_s:
        limit = decode_speed_limit_tps(bandwidth_gb_s, file_gb)
        print(f"decode speed limit at {bandwidth_gb_s:.0f} GB/s: {limit:.0f} tokens/s "
                f"(ceiling, assumes the whole model is in VRAM)")
    
    else:
        print("decode speed limit: bandwidth could not be measured (torch or GPU missing)")


def calculation_done_by_hand(r , k_v , k_v_heads , out):
    return r*(k_v_heads*k_v+ out)

def beyond_memory_weights():
    return True
# bytes per parameter for each format you can ask for on the command line
BYTES_PER_PARAM = {
    "fp32": 4,
    "fp16": 2,
    "bf16": 2,
    "int8": 1,
    "4bit": 0.5,   # nominal: real 4-bit files are bigger (scales, 16-bit embeddings)
}

if __name__ == "__main__":
    from Stage1.hardware import get_loaded_model_info, get_model_size_gb, measure_bandwidth_gb_s

    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:1.5b"
    ctx   = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
    fmt   = sys.argv[3] if len(sys.argv) > 3 else None     # None = what Ollama has

    if fmt is not None and fmt not in BYTES_PER_PARAM:
        raise SystemExit(f"unknown format '{fmt}', choose from {list(BYTES_PER_PARAM)}")

    meta = fetch_metadata(model)

    if fmt is None:                                   # real GGUF file in Ollama
        file_gb = get_model_size_gb(model)
        loaded  = get_loaded_model_info(model)
    else:                                             # hypothetical format: pure arithmetic
        file_gb = weight_memory_gb(meta["params"], BYTES_PER_PARAM[fmt])
        loaded  = None                                # nothing real to compare with

    bw = measure_bandwidth_gb_s()
    report(model, meta, file_gb, loaded["size_gb"] if loaded else None,
           bandwidth_gb_s=bw, ctx=ctx)