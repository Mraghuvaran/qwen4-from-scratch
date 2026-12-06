import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import inventory, read_rows
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant-q4k", "UD-Q4_K_M",
                    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
meta, tensors, ds = inventory(path, read_bytes=64 * 1024 * 1024)
byname = {t["name"]: t for t in tensors}
for name in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight", "blk.8.ffn_gate_exps.weight",
             "blk.0.ffn_down_exps.weight", "token_embd.weight"):
    t = byname[name]
    r0, r1 = (0, 2) if len(t["shape"]) == 3 else (0, 4)
    a = read_rows(path, t, ds, r0, r1)
    print(f"{name} [{t['type_name']}] rows{r0}:{r1} shape={a.shape} finite={np.all(np.isfinite(a))} "
          f"mean={a.mean():.3g} std={a.std():.4g} max={np.abs(a).max():.4g}")
print("meta norm/routing keys:")
for k in sorted(meta):
    if any(s in k for s in ("norm", "expert", "rope", "hc_", "hyper", "indexer", "ple", "ngram", "router")):
        v = meta[k]
        print(f"  {k} = {str(v)[:120]}")
