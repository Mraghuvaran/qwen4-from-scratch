"""Run when a GGUF shard is fully (or largely) on disk:
inventory + per-type dequant sanity stats for sample tensors.
Reads header from the first 256MB; dequantizes via gguf_reader (validated
types only — K-types raise until implemented+validated here)."""
import os, sys, glob, collections
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from gguf_reader import inventory, read_tensor

def find_file():
    root = os.path.join(HERE, "quant-q4k")
    cands = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
             if os.path.isfile(p) and os.path.getsize(p) > 1_000_000
             and not p.endswith(".lock")]
    done = [p for p in cands if p.endswith(".gguf")]
    return max(done, key=os.path.getsize) if done else (max(cands, key=os.path.getsize) if cands else None)

path = sys.argv[1] if len(sys.argv) > 1 else find_file()
print("file:", path, f"{os.path.getsize(path)/1e9:.2f} GB" if path else "")
meta, tensors, ds = inventory(path, read_bytes=256*1024*1024)
print(f"data_start={ds} tensors={len(tensors)} types={collections.Counter(t['type_name'] for t in tensors)}")
for k in sorted(meta):
    if any(s in k for s in ("architecture","block_count","context_length","embedding_length","feed_forward","head_count","expert","rope","file_type","quantization","vq","vocab")):
        print(f"meta {k} = {meta[k]!r}")
# sample one tensor of each type for dequant sanity (if implemented)
seen = {}
for t in tensors: seen.setdefault(t["type_name"], t)
for tn, t in sorted(seen.items()):
    try:
        a = read_tensor(path, t, ds)
        print(f"{tn:8s} {t['name']:60s} shape={a.shape} finite={np.all(np.isfinite(a))} "
              f"mean={a.mean():.4g} std={a.std():.4g} max={np.abs(a).max():.4g}")
    except Exception as e:
        print(f"{tn:8s} {t['name']:60s} NOT_DEQUANTIZED: {e}")
print("== blk.0 tensors ==")
for t in tensors:
    if t["name"].startswith("blk.0."): print(" ", t["name"], t["shape"], t["type_name"])
