"""Decode tok/s vs context length. KV cache is filled with synthetic
K/V (timing depends on sequence length, not values), then steps are timed
at that position. GDN state stays zero (constant cost, length-independent)."""
import json, os, sys, time, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Cfg, Dims, Model
preset = sys.argv[1] if len(sys.argv) > 1 else "proxy"
cfgd = json.load(open(os.path.join(HERE, "best-config.json")))
knobs = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd and k not in ("expert_backend", "cs_pool")}
knobs["expert_backend"] = "numpy"
if preset == "real":
    dims = Dims(hidden=2048, layers=4, vocab=16384, experts=64, topk=8, moe_inter=512,
                full_heads=16, full_kv=2, head_dim=256, lin_k_heads=16, lin_k_dim=128,
                lin_v_heads=32, lin_v_dim=128, max_pos=70000)
else:
    dims = Dims(max_pos=70000)
m = Model(dims, Cfg(**knobs), seed=1234)
d = m.dims
full_layers = [i for i, t in enumerate(d.layer_types) if t == "full"]
kv_bytes_per_tok = len(full_layers) * d.full_kv * d.head_dim * 2 * 4
print(f"preset={preset} full_layers={len(full_layers)} kv_MB_per_1k_tok={kv_bytes_per_tok*1000/1e6:.1f}", flush=True)
rng = np.random.default_rng(9)
for ctx in (1024, 4096, 8192, 16384, 32768, 65536):
    st = m.new_state()
    for li in full_layers:
        st[li]["K"][:, :ctx] = (rng.standard_normal((d.full_kv, ctx, d.head_dim)) * 0.02).astype(st[li]["K"].dtype)
        st[li]["V"][:, :ctx] = (rng.standard_normal((d.full_kv, ctx, d.head_dim)) * 0.02).astype(st[li]["V"].dtype)
    toks = rng.integers(0, d.vocab, size=27)
    for j in range(3): m.step(int(toks[j]), st, ctx + j)  # warmup
    times = []
    for j in range(3, 27):
        t0 = time.perf_counter(); m.step(int(toks[j]), st, ctx + j); times.append(time.perf_counter() - t0)
    med = statistics.median(times) * 1000
    print(json.dumps({"ctx": ctx, "ms_per_token": round(med, 2), "tok_s": round(1000 / med, 1),
                      "kv_MB": round(kv_bytes_per_tok * ctx / 1e6, 1)}), flush=True)
print("LONGCTX_DONE")
