import os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel
tok = Tokenizer()
ids = tok.encode("<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n")
m = RealModel(expert_cache=1024)
m.debug_ple = True
for pos, tid in enumerate(ids[:6]):
    print(f"pos {pos} tok {tid} {ascii(tok.decode([tid]))}", flush=True)
    m.step(int(tid), pos)
print("PLE_PROBE_DONE")
