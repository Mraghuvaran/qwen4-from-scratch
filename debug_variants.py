"""Ablation debug: toggle one mapping hypothesis at a time, same process
(warm dense/expert caches), report top-5 next tokens + 6 greedy tokens."""
import os, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel

tok = Tokenizer()
prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
ids = tok.encode(prompt)
m = RealModel(expert_cache=1024)
BS = {"swap_ba": 1}
VARIANTS = [
    ("Z1_ba_interleave", {"ba_interleave": 1}),
    ("Z2_swap+hc_inj_first", {**BS, "hc_inj_first": 1}),
    ("Z3_swap+attn_q_block", {**BS, "attn_q_block": 1}),
    ("Z4_swap+ple_conv_rev", {**BS, "ple_conv_rev": 1}),
    ("Z5_swap+ple_mult_rev", {**BS, "ple_mult_rev": 1}),
    ("Z6_swap+z_first", {**BS, "z_first": 1}),
]
for name, v in VARIANTS:
    t0 = time.time(); m.variant = v; m.reset()
    logits = None
    for pos, tid in enumerate(ids): logits = m.step(int(tid), pos)
    top = np.argsort(-logits)[:5]
    gen = []
    lg = logits
    for j in range(6):
        nid = int(np.argmax(lg)); gen.append(nid)
        lg = m.step(nid, len(ids) + j)
    print(f"{name}: top5={[tok.decode([int(t)]) for t in top]} gen={ascii(tok.decode(gen))} ({time.time()-t0:.0f}s)", flush=True)
print("DEBUG_DONE")
