"""Micro-benchmark weight-storage schemes for matvec (decode bandwidth lever).
f32 direct vs int8 block-dequant vs bf16/f16 block-convert-then-matvec.
Single thread. Reports ms/call, effective stored-GB/s, and max err vs f32.
Caveat: same matrix reused -> cache-assisted; engine benchmark decides."""
import numpy as np, time
rng = np.random.default_rng(0)

def bench(fn, reps):
    fn()
    t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps * 1000

def run_shape(O, I):
    W = (rng.random((O, I), dtype=np.float32) - 0.5) * 0.04
    x = (rng.random(I, dtype=np.float32) - 0.5) * 0.1
    ref = W @ x
    reps = max(5, min(200, int(2e8 / (O * I))))
    out = {}
    out["f32"] = (bench(lambda: W @ x, reps), W.nbytes / 1e9)
    # int8 per-row
    scale = np.max(np.abs(W), axis=1) / 127.0
    Wq = np.round(W / scale[:, None]).astype(np.int8)
    for B in (64, 128, 256):
        def f(B=B):
            y = np.empty(O, dtype=np.float32)
            for s in range(0, O, B):
                y[s:s+B] = (Wq[s:s+B].astype(np.float32) * scale[s:s+B, None]) @ x
            return y
        err = np.max(np.abs(f() - ref))
        out[f"int8_b{B}"] = (bench(f, reps), (Wq.nbytes + scale.nbytes) / 1e9, err)
    # bf16 stored as uint16 bit pattern of the f32 view's top half
    Wbf = W.view(np.uint16)[:, 1].copy() if False else (W.view(np.uint32) >> 16).astype(np.uint16)
    def fbf():
        y = np.empty(O, dtype=np.float32)
        for s in range(0, O, 256):
            y[s:s+256] = ((Wbf[s:s+256].astype(np.uint32) << 16).view(np.float32)) @ x
        return y
    out["bf16_b256"] = (bench(fbf, reps), Wbf.nbytes / 1e9, np.max(np.abs(fbf() - ref)))
    # f16 storage, block convert
    W16 = W.astype(np.float16)
    def f16():
        y = np.empty(O, dtype=np.float32)
        for s in range(0, O, 256):
            y[s:s+256] = W16[s:s+256].astype(np.float32) @ x
        return y
    out["f16_b256"] = (bench(f16, reps), W16.nbytes / 1e9, np.max(np.abs(f16() - ref)))
    print(f"== {O}x{I} f32={W.nbytes/1e6:.0f}MB reps={reps}")
    for k, v in out.items():
        ms, gb = v[0], v[1]
        err = f" err={v[2]:.2e}" if len(v) > 2 else ""
        print(f"  {k:10s} {ms:8.3f} ms  stored-GB/s={gb/(ms/1000):7.1f}{err}")

for shape in [(512, 1024), (1024, 1024), (1024, 2048), (2048, 2048), (8192, 2048)]:
    run_shape(*shape)
