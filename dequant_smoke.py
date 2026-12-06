"""Smoke-test dequantizers on random blocks: shape/finite/range only.
(Real validation = distribution stats on the downloaded tensors.)"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import _dequant_raw, BLOCK, TYPE_NAMES
rng = np.random.default_rng(0)
# anchor checks with known values
b = np.zeros(34, dtype=np.uint8); b[:2] = np.array([1.0], dtype="<f2").view(np.uint8); b[2:34] = (np.arange(32) - 16).astype(np.int8).view(np.uint8)
v = _dequant_raw(b.tobytes(), 8, 32); assert np.allclose(v, np.arange(32) - 16), v[:5]
print("Q8_0 anchor OK")
for typ, name in [(2,"Q4_0"),(3,"Q4_1"),(6,"Q5_0"),(10,"Q2_K"),(11,"Q3_K"),(12,"Q4_K"),(13,"Q5_K"),(14,"Q6_K")]:
    epb, bpb = BLOCK[typ]
    raw = rng.integers(0, 256, size=bpb * 7, dtype=np.uint8).tobytes()
    # sane f16 scales: zero the scale fields roughly by using small bytes is unnecessary;
    # just check shape/finite (random f16 may overflow to inf in some fields - count them)
    v = _dequant_raw(raw, typ, epb * 7)
    assert v.size == epb * 7, (name, v.size)
    print(f"{name}: size OK finite_frac={np.isfinite(v).mean():.3f} range=[{np.nanmin(v):.3g},{np.nanmax(v):.3g}]")
print("SMOKE_DONE")
