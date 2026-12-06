"""100-iteration hill-climb (inference-optimisation skill methodology).

Coordinate descent over one-change-at-a-time dimensions. Per dimension:
control(best) -> candidates -> control(best). Accept a candidate only if it
beats the neighbouring controls' median by >3%. Interleaved controls expose
machine drift. Exactly 100 trials are recorded in ledger.jsonl.
Threads are set via env vars in a fresh subprocess (BLAS reads them at import).
"""
import json, os, subprocess, sys, time, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "ledger.jsonl")
PLAN = os.path.join(HERE, "PLAN.md")
CFGDIR = os.path.join(HERE, "configs")
os.makedirs(CFGDIR, exist_ok=True)

BASE = {"dtype": "float32", "layout": "orig", "expert_mode": "loop_sep",
        "fuse_inproj": False, "rope": "onfly", "attn_impl": "loop_heads",
        "kv_impl": "concat", "norm_impl": "alloc", "threads": 8,
        "repeats": 1, "warmup_tokens": 4, "seq_len": 16}
DIMS = [  # (config key, values)
    ("threads", [1, 2, 4, 6, 8, 12, 16, 24]),
    ("dtype", ["float32", "float16"]),
    ("layout", ["orig", "T"]),
    ("expert_mode", ["loop_sep", "fused", "batched"]),
    ("fuse_inproj", [False, True]),
    ("rope", ["onfly", "precomp"]),
    ("attn_impl", ["loop_heads", "vec"]),
    ("kv_impl", ["concat", "prealloc"]),
    ("norm_impl", ["alloc", "inplace"]),
]

state = {"idx": 0, "best": dict(BASE), "best_score": None}

def plan_log(line):
    with open(PLAN, "a", encoding="utf-8") as f: f.write(line + "\n")
    print(line, flush=True)

def run_trial(cfg, label, dim="--", value="--"):
    i = state["idx"]; state["idx"] += 1
    path = os.path.join(CFGDIR, f"trial_{i:03d}.json")
    json.dump(cfg, open(path, "w"), indent=1)
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[v] = str(cfg.get("threads", 8))
    t0 = time.perf_counter()
    rec = {"trial": i, "label": label, "dim": dim, "value": value, "cfg": cfg}
    try:
        r = subprocess.run([sys.executable, os.path.join(HERE, "bench_one.py"), "--config", path],
                           capture_output=True, text=True, timeout=180, env=env)
        line = [l for l in r.stdout.strip().splitlines() if l.startswith("{")][-1]
        res = json.loads(line)
        rec.update(res); rec["ok"] = True; rec["score_tok_s"] = res["tok_s"]
        if r.returncode != 0: rec["stderr_tail"] = r.stderr[-500:]
    except Exception as e:
        rec.update({"ok": False, "score_tok_s": 0.0, "error": f"{type(e).__name__}: {e}"})
    rec["wall_s"] = round(time.perf_counter() - t0, 3)
    with open(LEDGER, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
    print(f"trial {i:03d} {label:38s} dim={dim} val={value!s:12s} "
          f"tok/s={rec.get('score_tok_s',0):8.2f} ms/tok={rec.get('ms_per_token_median',0):8.2f} "
          f"hash={rec.get('hash','-')} wall={rec['wall_s']}s", flush=True)
    return rec.get("score_tok_s", 0.0), rec

def main():
    open(LEDGER, "w").close()
    plan_log("\n## 100-iteration hill-climb started")
    s, _ = run_trial(state["best"], "baseline")
    state["best_score"] = s
    plan_log(f"- baseline: {s:.2f} tok/s")
    pass_no = 0
    while state["idx"] < 100:
        pass_no += 1
        for dim, values in DIMS:
            if state["idx"] >= 100: break
            controls = []
            cs, _ = run_trial(state["best"], f"control-before-{dim}", dim, state["best"].get(dim))
            controls.append(cs)
            cands = []
            for v in values:
                if state["idx"] >= 100: break
                if v == state["best"].get(dim): continue
                cfg = dict(state["best"]); cfg[dim] = v
                s, _ = run_trial(cfg, f"cand-{dim}", dim, v)
                cands.append((s, v))
            if state["idx"] < 100:
                cs2, _ = run_trial(state["best"], f"control-after-{dim}", dim, state["best"].get(dim))
                controls.append(cs2)
            ctrl_med = statistics.median(controls) if controls else (state["best_score"] or 0)
            if cands:
                s_best, v_best = max(cands)
                if s_best > ctrl_med * 1.03:
                    plan_log(f"- pass{pass_no} {dim}={v_best!r}: ACCEPT {s_best:.2f} tok/s vs control median {ctrl_med:.2f} (x{s_best/ctrl_med:.2f})")
                    state["best"][dim] = v_best; state["best_score"] = s_best
                else:
                    plan_log(f"- pass{pass_no} {dim}: REJECT best cand {v_best!r} {s_best:.2f} vs control median {ctrl_med:.2f}")
                    state["best_score"] = ctrl_med
    json.dump(state["best"], open(os.path.join(HERE, "best-config.json"), "w"), indent=1)
    plan_log(f"\n## STATUS after 100 trials\n- best: {json.dumps(state['best'])}\n- best_score_tok_s: {state['best_score']:.2f}")
    print("DONE100 best=", json.dumps(state["best"]), flush=True)

if __name__ == "__main__": main()
