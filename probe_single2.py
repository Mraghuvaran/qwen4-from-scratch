import os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel

tok = Tokenizer()
m = RealModel(expert_cache=1024)
BASE = {"ple_off": 1, "swap_ba": 1}
VARIANTS = [
    ("base", {}),
    ("hc_inj_first", {"hc_inj_first": 1}),
    ("attn_q_block", {"attn_q_block": 1}),
    ("conv_reversed", {"conv_reversed": 1}),
    ("no_renorm", {"no_renorm": 1}),
    ("z_first", {"z_first": 1}),
    ("gdn_qkv_interleave", {"gdn_qkv_interleave": 1}),
    ("gdn_qvk", {"gdn_qvk": 1}),
]
for name, extra in VARIANTS:
    m.variant = {**BASE, **extra}
    for word in ("France", "Paris"):
        ids = tok.encode(word)
        m.reset()
        logits = m.step(int(ids[-1]), 0)
        top = np.argsort(-logits)[:5]
        print(f"[{name}] {word}: {[tok.decode([int(t)]) for t in top]}", flush=True)
print("PROBE2_DONE")
