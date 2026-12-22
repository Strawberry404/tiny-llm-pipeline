import requests


def fetch_metadata(model_name="llama3.1:8b", ollama_host="http://localhost:11434"):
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


f = fetch_metadata()
print(f)


PARAMS = 1_500_000_000          # rounded; the real count is a bit higher (~1.54B)
