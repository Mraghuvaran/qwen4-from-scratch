import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import inventory, read_tensor
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant-q4k", "UD-Q4_K_M",
                    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
meta, tensors, ds = inventory(path, read_bytes=64 * 1024 * 1024)
byname = {t["name"]: t for t in tensors}
for name in ("blk.0.hc_attn_norm.weight", "blk.0.hc_ffn_norm.weight", "blk.0.ssm_norm.weight",
             "blk.3.attn_q_norm.weight", "blk.3.attn_k_norm.weight", "blk.3.indexer.q_norm.weight",
             "blk.3.indexer.k_norm.weight", "output_hc_norm.weight", "blk.1.ple.norm_query.weight" ):
    if name not in byname: print(name, "MISSING"); continue
    a = read_tensor(path, byname[name], ds)
    print(f"{name:38s} mean={a.mean():+.4f} std={a.std():.4f} min={a.min():+.3f} max={a.max():+.3f} frac_neg={(a<0).mean():.2f}")
