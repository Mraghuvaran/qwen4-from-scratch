"""Extension sweep X0.. on the dtype-leak-fixed engine (inplace RMSNorm keeps
f32 activations; alloc RMSNorm promoted to f64 and upcast every weight).
Separate from the official 100-trial ledger. Base = accepted best from the
100 (threads=1, attn=vec) + norm=inplace."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = {"dtype": "float32", "layout": "orig", "expert_mode": "loop_sep", "fuse_inproj": False,
        "rope": "onfly", "attn_impl": "vec", "kv_impl": "concat", "norm_impl": "inplace",
        "threads": 1, "repeats": 2, "warmup_tokens": 4, "seq_len": 16}
TRIALS = [
    ("X0_base_inplace", {}),
    ("X1_+T", {"layout": "T"}),
    ("X2_+threads4", {"threads": 4}),
    ("X3_+threads8", {"threads": 8}),
    ("X4_+threads12", {"threads": 12}),
    ("X5_+fused", {"expert_mode": "fused"}),
    ("X6_+batched", {"expert_mode": "batched"}),
    ("X7_+T+fused", {"layout": "T", "expert_mode": "fused"}),
    ("X8_+T+batched", {"layout": "T", "expert_mode": "batched"}),
    ("X9_+T+threads8", {"layout": "T", "threads": 8}),
    ("X10_+fp16", {"dtype": "float16"}),
    ("X11_+rope_precomp", {"rope": "precomp"}),
    ("X12_+kv_prealloc", {"kv_impl": "prealloc"}),
    ("X13_+fuse_inproj", {"fuse_inproj": True}),
    ("X14_base_again", {}),
]
out = open(os.path.join(HERE, "extension2-ledger.jsonl"), "w")
for label, over in TRIALS:
    cfg = dict(BASE); cfg.update(over)
    path = os.path.join(HERE, "configs", f"ext2_{label}.json")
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
    print(f"{label:22s} tok/s={rec.get('tok_s',0):8.2f} ms/tok={rec.get('ms_per_token_median',0):8.2f} hash={rec.get('hash','-')}", flush=True)
    if "stderr_tail" in rec: print(rec["stderr_tail"], flush=True)
print("EXT2_DONE")
