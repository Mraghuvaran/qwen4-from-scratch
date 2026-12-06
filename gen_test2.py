import os, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel

tok = Tokenizer()
m = RealModel(expert_cache=1024)
BASE_PROMPT = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
BJ = {"conv_reversed": 1, "ba_interleave": 1}
CONFIGS = [
    ("K1_ba_int_swap", {"conv_reversed": 1, "ba_interleave_swap": 1}, BASE_PROMPT, 12),
    ("K2_+z_first", {**BJ, "z_first": 1}, BASE_PROMPT, 12),
    ("K3_+hc_inj_first", {**BJ, "hc_inj_first": 1}, BASE_PROMPT, 12),
    ("K4_+attn_q_block", {**BJ, "attn_q_block": 1}, BASE_PROMPT, 12),
    ("K5_+no_renorm", {**BJ, "no_renorm": 1}, BASE_PROMPT, 12),
]
for name, variant, prompt, ngen in CONFIGS:
    ids = tok.encode(prompt)
    m.variant = variant; m.reset(); t0 = time.time()
    logits = None
    for pos, tid in enumerate(ids): logits = m.step(int(tid), pos)
    gen = []
    for j in range(ngen):
        nid = int(np.argmax(logits)); gen.append(nid)
        if nid in (248046, 248044): break
        logits = m.step(nid, len(ids) + j)
    print(f"[{name}] gen={ascii(tok.decode(gen))} ({time.time()-t0:.0f}s)", flush=True)
print("GEN2_DONE")
