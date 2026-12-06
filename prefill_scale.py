"""TTFT scaling: chunked-prefill time at 512/2048/8192 tokens (proxy dims,
8 threads via env), fit time = a*T + b*T^2 (linear projections/MoE +
quadratic full-attention), extrapolate 32k/64k."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Cfg, Dims, Model
cfgd = json.load(open(os.path.join(HERE, "best-config.json")))
knobs = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd and k not in ("expert_backend", "cs_pool")}
knobs["expert_backend"] = "numpy"
m = Model(Dims(max_pos=9000), Cfg(**knobs), seed=1234)
rng = np.random.default_rng(4)
pts = []
for T in (512, 2048, 8192):
    seq = rng.integers(0, m.dims.vocab, size=T).tolist()
    st = m.new_state(); t0 = time.perf_counter()
    for s in range(0, T, 1024):
        chunk = seq[s:s + 1024]
        _, st = m.prefill(chunk, st, start_pos=s, want_all_logits=False)
    dt = time.perf_counter() - t0; pts.append((T, dt))
    print(json.dumps({"T": T, "s": round(dt, 2), "tok_s": round(T / dt, 1)}), flush=True)
A = np.array([[T, T * T] for T, _ in pts], dtype=float); y = np.array([d for _, d in pts])
(a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
print(f"fit a={a*1000:.3f} ms/tok  b={b:.3e} s/tok^2")
for T in (32768, 65536):
    pred = a * T + b * T * T
    print(json.dumps({"T_extrapolated": T, "pred_s": round(float(pred), 1), "pred_tok_s": round(T / float(pred), 1)}))
print("PREFILL_SCALE_DONE")
