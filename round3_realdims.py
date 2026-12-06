"""Round-3 at real per-layer dims: numpy vs C# helper decode."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = json.load(open(os.path.join(HERE, "configs", "qualify_real_best_0.json")))
BASE.pop("_provenance", None)
TRIALS = [
    ("rd_np", {"expert_backend": "numpy"}),
    ("rd_cs1", {"expert_backend": "csharp", "cs_pool": 1}),
    ("rd_cs4", {"expert_backend": "csharp", "cs_pool": 4}),
    ("rd_np2", {"expert_backend": "numpy"}),
]
out = open(os.path.join(HERE, "round3-realdims-ledger.jsonl"), "w")
for label, over in TRIALS:
    cfg = dict(BASE); cfg.update(over)
    path = os.path.join(HERE, "configs", f"round3_{label}.json")
    json.dump(cfg, open(path, "w"), indent=1)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = "1"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_one.py"), "--config", path],
                       capture_output=True, text=True, timeout=1200, env=env)
    try:
        res = json.loads([l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1])
    except Exception:
        res = {"tok_s": 0.0, "ms_per_token_median": 0.0, "hash": "-", "stderr_tail": r.stderr[-800:]}
    rec = {"label": label, **res, "wall_s": round(time.perf_counter() - t0, 2)}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(f"{label:10s} tok/s={rec.get('tok_s',0):8.2f} ms/tok={rec.get('ms_per_token_median',0):8.2f} hash={rec.get('hash','-')} wall={rec['wall_s']}s", flush=True)
    if "stderr_tail" in rec: print(rec["stderr_tail"], flush=True)
print("RD3_DONE")
