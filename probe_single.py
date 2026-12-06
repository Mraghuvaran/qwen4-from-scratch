import os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel

tok = Tokenizer()
m = RealModel(expert_cache=1024)
for vname, variant in [("ple_off+swap", {"swap_ba": 1, "ple_off": 1}), ("ple_off", {"ple_off": 1})]:
    m.variant = variant
    for word in ("Paris", "Hello", "France"):
        ids = tok.encode(word)
        m.reset()
        logits = m.step(int(ids[-1]), 0)
        top = np.argsort(-logits)[:8]
        print(f"[{vname}] after {word!r}: top={[tok.decode([int(t)]) for t in top]}", flush=True)
print("SINGLE_DONE")
