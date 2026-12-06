"""Per-layer activation norms for one token: find where magnitudes break."""
import os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import read_rows
from real_engine import RealModel

m = RealModel(expert_cache=1024)
m.variant = {}
tok, pos = 3710, 3
emb = read_rows(m.path, m.byname["token_embd.weight"], m.ds, tok, tok + 1)[0]
print(f"emb norm={np.linalg.norm(emb):.2f} (per-elem rms={np.sqrt(np.mean(emb**2)):.4f})")
hyper = np.concatenate([emb] * 4)
for li in range(m.nlayers):
    P = m._dense_layer(li); st = m.state[li]
    mixed, inj = m._gated_residual(hyper, P, "attn")
    y = m._gdn(mixed, li, st) if m.layer_types[li] == "linear_attention" else m._full_attn(mixed, pos, li, st)
    hyper = hyper + (y[None, :] * inj[:, None]).reshape(-1)
    mixed2, inj2 = m._gated_residual(hyper, P, "ffn")
    y2 = m._moe(mixed2, li)
    hyper = hyper + (y2[None, :] * inj2[:, None]).reshape(-1)
    if li < 6 or li >= 37:
        print(f"L{li} {m.layer_types[li][:4]} mixed={np.linalg.norm(mixed):.1f} inj={np.round(inj,2)} "
              f"attn_out={np.linalg.norm(y):.1f} mixed2={np.linalg.norm(mixed2):.1f} inj2={np.round(inj2,2)} "
              f"moe_out={np.linalg.norm(y2):.1f} hyper={np.linalg.norm(hyper):.1f}", flush=True)
print("PROBE_DONE")
