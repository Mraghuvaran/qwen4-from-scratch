import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import inventory, read_tensor
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant-q4k", "UD-Q4_K_M",
                    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
meta, tensors, ds = inventory(path, read_bytes=64 * 1024 * 1024)
byname = {t["name"]: t for t in tensors}
def rn(a): return np.sqrt(np.mean(a.astype(np.float64) ** 2, axis=-1))
def show(name, slices):
    a = read_tensor(path, byname[name], ds)
    print(name, a.shape, byname[name]["type_name"])
    for label, sl in slices:
        sub = a[sl]
        print(f"  {label:18s} rms={rn(sub).mean():.4f} mean={sub.mean():.2e} std={sub.std():.4f}")
show("blk.0.attn_qkv_gate.weight", [("0:2048", slice(0, 2048)), ("2048:4096", slice(2048, 4096)),
                                    ("4096:8192", slice(4096, 8192)), ("8192:12288", slice(8192, 12288))])
show("blk.0.ssm_beta_alpha.weight", [("0:32", slice(0, 32)), ("32:64", slice(32, 64))])
show("blk.0.hc_attn_down_inject.weight", [("0:4", slice(0, 4)), ("4:256", slice(4, 256)), ("256:260", slice(256, 260))])
show("blk.3.attn_q.weight", [("0:256(head0q)", slice(0, 256)), ("256:512(head0gate)", slice(256, 512)),
                             ("4048:4304(head15q?)", slice(4048, 4304))])
# per-head q/gate check: rows grouped by 512 per head
a = read_tensor(path, byname["blk.3.attn_q.weight"], ds)
r = rn(a).reshape(16, 2, 256)
print("attn_q per-head rms first-half vs second-half (head0):", r[0, 0].mean(), r[0, 1].mean())
print("attn_q all heads first-half mean:", r[:, 0].mean(), "second-half mean:", r[:, 1].mean())
