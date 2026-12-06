import os, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel

tok = Tokenizer()
ids = tok.encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n")
m = RealModel(expert_cache=1024)
for name, variant in [("P1_+ple_conv_rev", {"ple_conv_rev": 1}),
                      ("P2_+hc_inj_first", {"hc_inj_first": 1}),
                      ("P3_+attn_q_block", {"attn_q_block": 1}),
                      ("P4_+z_first", {"z_first": 1}),
                      ("P5_+no_renorm", {"no_renorm": 1})]:
    m.variant = variant; m.reset(); t0 = time.time()
    logits = None
    for pos, tid in enumerate(ids): logits = m.step(int(tid), pos)
    gen = []
    for j in range(16):
        nid = int(np.argmax(logits)); gen.append(nid)
        if nid in (248046, 248044): break
        logits = m.step(nid, len(ids) + j)
    print(f"[{name}] gen={ascii(tok.decode(gen))} ({time.time()-t0:.0f}s)", flush=True)
print("GENFULL_DONE")
