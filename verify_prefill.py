import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Cfg, Dims, Model
cfgd = json.load(open(os.path.join(HERE, "best-config.json")))
knobs = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd}
m = Model(Dims(), Cfg(**knobs), seed=1234)
rng = np.random.default_rng(3)
seq = rng.integers(0, m.dims.vocab, size=37).tolist()
st = m.new_state(); step_logits = []
for p, t in enumerate(seq): step_logits.append(m.step(int(t), st, p))
step_logits = np.array(step_logits)
all_logits, st2 = m.prefill(seq, want_all_logits=True)
diff = np.abs(all_logits - step_logits)
agree = np.mean(np.argmax(all_logits, -1) == np.argmax(step_logits, -1))
print(f"prefill-vs-step max_abs_diff={diff.max():.3e} mean_abs_diff={diff.mean():.3e} argmax_agree={agree*100:.1f}%")
# continuation: prefill first 20, then step the rest
_, st3 = m.prefill(seq[:20])
cont = []
for p in range(20, len(seq)): cont.append(m.step(int(seq[p]), st3, p))
cont = np.array(cont)
diff2 = np.abs(cont - step_logits[20:])
agree2 = np.mean(np.argmax(cont, -1) == np.argmax(step_logits[20:], -1))
print(f"continuation    max_abs_diff={diff2.max():.3e} mean_abs_diff={diff2.mean():.3e} argmax_agree={agree2*100:.1f}%")
ok = diff.max() < 5e-3 and agree == 1.0 and diff2.max() < 5e-3 and agree2 == 1.0
print("VERIFY_PASS" if ok else "VERIFY_FAIL")
