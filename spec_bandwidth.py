"""DeepSeek-report gating experiments for speculative decoding:
1) chunked-prefill correctness (start_pos>0) vs step loop
2) verify-bandwidth gate: batched-verify positions/s for n=1..8 vs step
   decode tok/s. If verify(n) positions/s does not beat step tok/s by
   enough for the acceptance math, MTP/prompt-lookup speculation is dead
   on this engine regardless of drafter quality.
Acceptance itself needs real weights (random proxy router/outputs are
meaningless for alpha) - measured separately once a quant is loaded."""
import copy, json, os, sys, time, statistics
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Cfg, Dims, Model
cfgd = json.load(open(os.path.join(HERE, "best-config.json")))
knobs = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd}
m = Model(Dims(), Cfg(**knobs), seed=1234)
rng = np.random.default_rng(5)
seq = rng.integers(0, m.dims.vocab, size=42).tolist()
# --- correctness: step vs chunked prefill ---
st = m.new_state(); step_logits = []
for p, t in enumerate(seq): step_logits.append(m.step(int(t), st, p))
step_logits = np.array(step_logits)
stc = m.new_state(); chunks = []
_, stc = m.prefill(seq[:20], stc, start_pos=0)
lg, stc = m.prefill(seq[20:30], stc, start_pos=20, want_all_logits=True); chunks.append(lg)
lg, stc = m.prefill(seq[30:], stc, start_pos=30, want_all_logits=True); chunks.append(lg)
chunk_all = np.concatenate([chunks[0], chunks[1]], axis=0) if False else np.concatenate(chunks, axis=0)
d1 = np.abs(chunk_all - step_logits[20:]).max()
agree1 = np.mean(np.argmax(chunk_all, -1) == np.argmax(step_logits[20:], -1))
print(f"chunked-prefill max_diff={d1:.3e} argmax_agree={agree1*100:.1f}%")
# --- bandwidth gate ---
prompt = rng.integers(0, m.dims.vocab, size=64).tolist()
_, base_st = m.prefill(prompt, start_pos=0)
def time_median(fn, reps=5):
    fn(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return statistics.median(ts)
def step16():
    s = copy.deepcopy(base_st)
    for p in range(64, 80): m.step(int(prompt[p % 64]), s, p)
t_step = time_median(step16, reps=3)
print(json.dumps({"mode": "step", "tok_s": round(16 / t_step, 1)}))
for n in (1, 2, 4, 6, 8):
    drafts = rng.integers(0, m.dims.vocab, size=n).tolist()
    def ver(drafts=drafts):
        s = copy.deepcopy(base_st)
        m.prefill(drafts, s, start_pos=64, want_all_logits=True)
    # deepcopy outside timing: pre-make snapshots
    snaps = [copy.deepcopy(base_st) for _ in range(6)]
    def ver2(snaps=snaps, drafts=drafts, n=n):
        s = snaps.pop()
        m.prefill(drafts, s, start_pos=64, want_all_logits=True)
    tv = time_median(ver2, reps=5)
    print(json.dumps({"mode": "verify", "n": n, "pos_per_s": round(n / tv, 1), "ms_per_round": round(tv * 1000, 2)}))
print("SPEC_BANDWIDTH_DONE")
