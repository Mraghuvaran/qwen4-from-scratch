"""Real-dims round2: threads / big_split at hidden2048 dims, post-fix engine."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(os.path.join(HERE, "configs", "qualify_real_best_0.json")))
base["repeats"] = 2
TRIALS = [
    ("T1_ctrl", {"threads": 1, "big_split": 0}),
    ("T12", {"threads": 12, "big_split": 0}),
    ("T4", {"threads": 4, "big_split": 0}),
    ("S4_t1", {"threads": 1, "big_split": 4}),
    ("S8_t1", {"threads": 1, "big_split": 8}),
    ("T1_ctrl2", {"threads": 1, "big_split": 0}),
]
out = open(os.path.join(HERE, "realdims-round2.jsonl"), "w")
for label, over in TRIALS:
    cfg = dict(base); cfg.update(over)
    path = os.path.join(HERE, "configs", f"rd2_{label}.json")
    json.dump(cfg, open(path, "w"), indent=1)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = str(cfg["threads"])
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_one.py"), "--config", path],
                       capture_output=True, text=True, timeout=600, env=env)
    try:
        res = json.loads([l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1])
    except Exception:
        res = {"tok_s": 0.0, "ms_per_token_median": 0.0, "hash": "-", "stderr_tail": r.stderr[-600:]}
    rec = {"label": label, "cfg_over": over, **res, "wall_s": round(time.perf_counter() - t0, 2)}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(f"{label:10s} tok/s={rec.get('tok_s',0):8.2f} ms/tok={rec.get('ms_per_token_median',0):8.2f} hash={rec.get('hash','-')}", flush=True)
    if "stderr_tail" in rec: print(rec["stderr_tail"], flush=True)
print("RD2_DONE")
