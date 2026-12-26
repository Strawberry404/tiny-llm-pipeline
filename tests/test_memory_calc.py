import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import Stage1.memory_calc as mc

QWEN = dict(kv_heads=2, head_dim=128, layers=28)   # worked out by hand on paper
PARAMS = 1_500_000_000

def test_kv_bytes_per_token_qwen():
    assert mc.kv_bytes_per_token(2, **QWEN) == 28672

def test_weight_memory():
    assert round(mc.weight_memory_gb(PARAMS, 2), 3) == 3.0
    assert round(mc.weight_memory_gb(PARAMS, 0.5), 3) == 0.75

def test_kv_cache_qwen():
    assert round(mc.kv_cache_gb(4096, 1, 2, **QWEN), 3) == 0.117
    assert round(mc.kv_cache_gb(4096, 8, 2, **QWEN), 3) == 0.94

def test_llama_8b_kv_per_token():
    assert mc.kv_bytes_per_token(2, kv_heads=8, head_dim=128, layers=32) == 131072