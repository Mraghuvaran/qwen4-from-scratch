"""Round-3 decode bench: numpy experts vs C# VNNI helper (pool1/pool4)."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"dtype": "float32", "layout": "orig", "expert_mode": "loop_sep", "fuse_inproj": False,
        "rope": "precomp", "attn_impl": "vec", "kv_impl": "prealloc", "norm_impl": "inplace",
        "threads": 1, "big_split": 0, "repeats": 2, "warmup_tokens": 4, "seq_len": 16}
TRIALS = [
    ("np_ctrl", {"expert_backend": "numpy"}),
    ("cs_pool1", {"expert_backend": "csharp", "cs_pool": 1}),
    ("cs_pool4", {"expert_backend": "csharp", "cs_pool": 4}),
    ("np_ctrl2", {"expert_backend": "numpy"}),
]
out = open(os.path.join(HERE, "round3-ledger.jsonl"), "w")
for label, over in TRIALS:
    cfg = dict(BASE); cfg.update(over)
    path = os.path.join(HERE, "configs", f"round3_{label}.json")
    json.dump(cfg, open(path, "w"), indent=1)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = "1"
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_one.py"), "--config", path],
                       capture_output=True, text=True, timeout=600, env=env)
    try:
        res = json.loads([l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1])
    except Exception:
        res = {"tok_s": 0.0, "ms_per_token_median": 0.0, "hash": "-", "stderr_tail": r.stderr[-800:], "stdout_tail": r.stdout[-300:]}
    rec = {"label": label, "cfg": cfg, **res, "wall_s": round(time.perf_counter() - t0, 2)}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(f"{label:10s} tok/s={rec.get('tok_s',0):8.2f} ms/tok={rec.get('ms_per_token_median',0):8.2f} hash={rec.get('hash','-')} gen_s={rec.get('gen_s',0)}", flush=True)
    if "stderr_tail" in rec: print(rec["stderr_tail"], rec.get("stdout_tail",""), flush=True)
print("ROUND3_DONE")
