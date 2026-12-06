"""TTFT lever bench: token-by-token prefill vs batched-GEMM prefill().
Threads via env (set before launch). Usage: bench_prefill.py [tokens]"""
import json, os, sys, time, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Cfg, Dims, Model
T = int(sys.argv[1]) if len(sys.argv) > 1 else 512
cfgd = json.load(open(os.path.join(HERE, "best-config.json")))
knobs = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd}
m = Model(Dims(), Cfg(**knobs), seed=1234)
rng = np.random.default_rng(11)
seq = rng.integers(0, m.dims.vocab, size=T).tolist()
def timeit(fn):
    fn()  # warm
    ts = []
    for _ in range(2):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)
def via_step():
    st = m.new_state()
    for p, t in enumerate(seq): m.step(int(t), st, p)
def via_prefill():
    m.prefill(seq)
s_step = timeit(via_step); s_pre = timeit(via_prefill)
print(json.dumps({"tokens": T, "step_s": round(s_step, 3), "step_tok_s": round(T / s_step, 1),
                  "prefill_s": round(s_pre, 3), "prefill_tok_s": round(T / s_pre, 1),
                  "speedup": round(s_step / s_pre, 2)}))
