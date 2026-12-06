"""Round-2 sweep: copy-eliminated engine (astype copy=False, grouped vec attn,
1-D RMSNorm dot) + big_split large-matvec thread pool. Separate ledger."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"dtype": "float32", "layout": "orig", "expert_mode": "loop_sep", "fuse_inproj": False,
        "rope": "precomp", "attn_impl": "vec", "kv_impl": "prealloc", "norm_impl": "inplace",
        "threads": 1, "big_split": 0, "repeats": 2, "warmup_tokens": 4, "seq_len": 16}
TRIALS = [
    ("R0_base", {}),
    ("R1_split2", {"big_split": 2}),
    ("R2_split4", {"big_split": 4}),
    ("R3_split8", {"big_split": 8}),
    ("R4_fused", {"expert_mode": "fused"}),
    ("R5_batched", {"expert_mode": "batched"}),
    ("R6_threads4", {"threads": 4}),
    ("R7_split4+fused", {"big_split": 4, "expert_mode": "fused"}),
    ("R8_base_again", {}),
]
out = open(os.path.join(HERE, "round2-ledger.jsonl"), "w")
for label, over in TRIALS:
    cfg = dict(BASE); cfg.update(over)
    path = os.path.join(HERE, "configs", f"round2_{label}.json")
    json.dump(cfg, open(path, "w"), indent=1)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = str(cfg["threads"])
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_one.py"), "--config", path],
                       capture_output=True, text=True, timeout=300, env=env)
    try:
        res = json.loads([l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1])
    except Exception:
        res = {"tok_s": 0.0, "ms_per_token_median": 0.0, "hash": "-", "stderr_tail": r.stderr[-800:]}
    rec = {"label": label, "cfg": cfg, **res, "wall_s": round(time.perf_counter() - t0, 2)}
    out.write(json.dumps(rec) + "\n"); out.flush()
    print(f"{label:18s} tok/s={rec.get('tok_s',0):8.2f} ms/tok={rec.get('ms_per_token_median',0):8.2f} hash={rec.get('hash','-')}", flush=True)
    if "stderr_tail" in rec: print(rec["stderr_tail"], flush=True)
print("ROUND2_DONE")
