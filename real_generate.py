"""First real-weights generation smoke test (core path, PLE skipped)."""
import os, sys, time
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bpe_tokenizer import Tokenizer
from real_engine import RealModel

tok = Tokenizer()
prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n"
ids = tok.encode(prompt)
print(f"prompt ids ({len(ids)}): {ids}", flush=True)
print(f"decoded check: {tok.decode(ids)!r}", flush=True)
m = RealModel()
m.reset()
t_all = time.time()
logits = None
for pos, tid in enumerate(ids):
    t0 = time.time(); logits = m.step(int(tid), pos)
    print(f"prompt pos {pos} tok={tid} {time.time()-t0:.1f}s argmax={int(np.argmax(logits))}", flush=True)
gen = []
for j in range(16):
    nid = int(np.argmax(logits)); gen.append(nid)
    piece = tok.decode([nid])
    print(f"gen {j}: id={nid} piece={ascii(piece)} cum={ascii(tok.decode(gen))}", flush=True)
    if nid in (248046, 248044): break
    t0 = time.time(); logits = m.step(nid, len(ids) + j)
    print(f"  step {time.time()-t0:.1f}s", flush=True)
print(f"total elapsed {time.time()-t_all:.1f}s")
print("GENERATION:", tok.decode(gen))
