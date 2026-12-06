import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import Cfg, Dims, Model
cfgd = json.load(open(os.path.join(HERE, "best-config.json")))
base = {k: cfgd[k] for k in Cfg().to_dict() if k in cfgd}
m_np = Model(Dims(), Cfg(**{**base, "expert_mode": "fused", "expert_backend": "numpy"}), seed=1234)
m_cs = Model(Dims(), Cfg(**{**base, "expert_mode": "fused", "expert_backend": "csharp", "cs_pool": 1}), seed=1234)
rng = np.random.default_rng(1)
x = rng.standard_normal(m_np.dims.hidden).astype(np.float32)
for li in (0, 3):
    L = m_np.layers[li]
    a = m_np.moe(m_np.rms(x, L["mlp_norm"]), L, li)
    b = m_cs.moe(m_cs.rms(x, m_cs.layers[li]["mlp_norm"]), m_cs.layers[li], li)
    err = np.abs(a - b); rel = err.max() / max(a.std(), 1e-9)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    print(f"layer {li}: max_abs_err={err.max():.4g} err_vs_std={rel:.3f} cosine={cos:.5f} out_std={a.std():.4g}")
seq = rng.integers(0, m_np.dims.vocab, size=8).tolist()
s1, s2 = m_np.new_state(), m_cs.new_state(); agree = 0
for p, t in enumerate(seq):
    l1 = m_np.step(int(t), s1, p); l2 = m_cs.step(int(t), s2, p)
    agree += int(np.argmax(l1) == np.argmax(l2))
    print(f"pos {p}: argmax np={np.argmax(l1)} cs={np.argmax(l2)} mean_abs_logit_diff={np.abs(l1-l2).mean():.4g}")
print(f"step argmax agreement {agree}/8")
m_cs._cs_proc.terminate()
print("CS_MOE_TEST_DONE")
