"""Qualification gates after the 100-trial loop (not part of the 100):
1) A/B best vs baseline at REAL per-layer dims (hidden 2048, 256-head-dim
   full attention, 512-wide MoE, vocab 16384 proxy, 64 experts stored /
   top-8 active = same active bytes/token as the real 256-expert model),
   alternating order, repeats=2 each, median tok/s.
2) Equivalence: greedy argmax sequence + hash must match baseline for a
   lossless winner (float32). fp16 winner would be flagged LOSSY.
3) Long-context stability: 512-token teacher-forced run at proxy dims,
   must complete with finite logits.
"""
import json, os, subprocess, sys, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
REAL_DIMS = {"hidden": 2048, "layers": 4, "vocab": 16384, "experts": 64, "topk": 8,
             "moe_inter": 512, "full_heads": 16, "full_kv": 2, "head_dim": 256,
             "lin_k_heads": 16, "lin_k_dim": 128, "lin_v_heads": 32, "lin_v_dim": 128,
             "max_pos": 4096}
BASE = {"dtype": "float32", "layout": "orig", "expert_mode": "loop_sep", "fuse_inproj": False,
        "rope": "onfly", "attn_impl": "loop_heads", "kv_impl": "concat", "norm_impl": "alloc",
        "repeats": 1, "warmup_tokens": 4, "seq_len": 16}

def run(cfg, tag, dims=None, threads=8):
    cfg = dict(cfg)
    if dims: cfg["dims"] = dims
    path = os.path.join(HERE, "configs", f"qualify_{tag}.json")
    json.dump(cfg, open(path, "w"), indent=1)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[v] = str(threads)
    r = subprocess.run([sys.executable, os.path.join(HERE, "bench_one.py"), "--config", path],
                       capture_output=True, text=True, timeout=1200, env=env)
    line = [l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1]
    return json.loads(line)

def main():
    best = json.load(open(os.path.join(HERE, "best-config.json")))
    threads = int(best.get("threads", 8))
    print("BEST:", json.dumps(best)); print("running real-dims A/B (this takes minutes)...", flush=True)
    scores = {"baseline": [], "best": []}; hashes = {}
    seqs = [("baseline", BASE), ("best", best), ("baseline", BASE), ("best", best)]
    for name, cfg in seqs:
        res = run(cfg, f"real_{name}_{len(scores[name])}", dims=REAL_DIMS, threads=threads)
        scores[name].append(res["tok_s"]); hashes[name] = (res["hash"], res["argmax_first8"])
        print(name, res, flush=True)
    med = {k: statistics.median(v) for k, v in scores.items()}
    print(json.dumps({"real_dims_median_tok_s": med,
                      "speedup": med["best"] / med["baseline"],
                      "hash_equal": hashes["baseline"][0] == hashes["best"][0],
                      "argmax8_equal": hashes["baseline"][1] == hashes["best"][1],
                      "best_dtype": best.get("dtype")}, indent=1))
    print("long-context 512tok proxy stability...", flush=True)
    lc = dict(best); lc.update({"seq_len": 512, "warmup_tokens": 4, "repeats": 1})
    res = run(lc, "longctx512", threads=threads)
    print("longctx512:", json.dumps(res))
    with open(os.path.join(HERE, "qualify-result.json"), "w") as f:
        json.dump({"median_tok_s_real_dims": med, "speedup_real_dims": med["best"] / med["baseline"],
                   "hash_equal": hashes["baseline"][0] == hashes["best"][0],
                   "argmax8_equal": hashes["baseline"][1] == hashes["best"][1],
                   "longctx512": res}, f, indent=1)

if __name__ == "__main__": main()
