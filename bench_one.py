"""Run ONE benchmark config (threads via env, set by orchestrator).
Prints one JSON line on stdout. Timed section = teacher-forced decode steps
after warmup; weights are generated untimed with a fixed seed."""
import argparse, hashlib, json, time, sys
import numpy as np
sys.path.insert(0, __file__.rsplit("\\", 1)[0] if "\\" in __file__ else __file__.rsplit("/", 1)[0])
from engine import Cfg, Dims, Model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfgd = json.load(open(args.config))
    knobs = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd}
    dims_d = cfgd.get("dims", {})
    dims = Dims(**dims_d) if dims_d else Dims()
    repeats = int(cfgd.get("repeats", 2))
    warm = int(cfgd.get("warmup_tokens", 4))
    seq_len = int(cfgd.get("seq_len", 16))
    t0 = time.perf_counter()
    model = Model(dims, Cfg(**knobs), seed=1234)
    gen_s = time.perf_counter() - t0
    # fixed teacher-forced input sequence (deterministic, knob-independent)
    rng = np.random.default_rng(7)
    seq = rng.integers(0, dims.vocab, size=seq_len).tolist()
    # warmup
    st = model.new_state()
    for p, t in enumerate(seq[:warm]): model.step(int(t), st, p)
    times, argmaxes, logit_means = [], [], []
    for _ in range(repeats):
        st = model.new_state()
        for p, t in enumerate(seq):
            ts = time.perf_counter()
            lg = model.step(int(t), st, p)
            dt = time.perf_counter() - ts
            if p >= warm:
                times.append(dt)
                argmaxes.append(int(np.argmax(lg)))
                logit_means.append(float(np.mean(lg)))
    per_token = np.array(times)
    med = float(np.median(per_token) * 1000)
    h = hashlib.sha256(np.array(argmaxes, dtype=np.int64).tobytes()
                       + np.array([round(m, 4) for m in logit_means]).tobytes()).hexdigest()[:16]
    print(json.dumps({"ms_per_token_median": med, "tok_s": 1000.0 / med,
                      "ms_per_token_min": float(per_token.min() * 1000),
                      "n_samples": len(times), "hash": h, "argmax_first8": argmaxes[:8],
                      "gen_s": gen_s, "finite": bool(np.all(np.isfinite(logit_means)))}))

if __name__ == "__main__": main()
