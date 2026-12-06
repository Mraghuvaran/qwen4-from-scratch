"""DeepSeek-scout experiment: L2-tile dequant matvec vs f32.
np.multiply(int8, scale, out=reused_f32_buf) per 128-row tile, never
materialising the whole matrix. Accept if stored-GB/s > ~55 at 8192x2048."""
import numpy as np, time
rng = np.random.default_rng(0)

def bench(fn, reps):
    fn(); t = time.perf_counter()
    for _ in range(reps): fn()
    return (time.perf_counter() - t) / reps * 1000

def shape_run(O, I):
    W = (rng.random((O, I), dtype=np.float32) - 0.5) * 0.04
    x = (rng.random(I, dtype=np.float32) - 0.5) * 0.1
    ref = W @ x
    reps = max(5, min(100, int(1e8 / (O * I))))
    print(f"== {O}x{I} reps={reps}")
    ms = bench(lambda: W @ x, reps); print(f"  f32            {ms:8.3f} ms  {W.nbytes/1e9/(ms/1000):6.1f} GB/s")
    scale = (np.max(np.abs(W), axis=1) / 127.0).astype(np.float32)
    Wq = np.round(W / scale[:, None]).astype(np.int8)
    for B in (128, 256):
        buf = np.empty((B, I), dtype=np.float32)
        def f(B=B, buf=buf):
            y = np.empty(O, dtype=np.float32)
            for s in range(0, O, B):
                e = min(s + B, O)
                np.multiply(Wq[s:e], scale[s:e, None], out=buf[:e - s])
                y[s:e] = buf[:e - s] @ x
            return y
        err = np.max(np.abs(f() - ref))
        ms = bench(f, reps); print(f"  int8_tile{B}    {ms:8.3f} ms  {Wq.nbytes/1e9/(ms/1000):6.1f} GB/s  err={err:.2e}")
    Wbf = (W.view(np.uint32) >> 16).astype(np.uint16)
    buf = np.empty((128, I), dtype=np.float32); bu = buf.view(np.uint32)
    def fbf():
        y = np.empty(O, dtype=np.float32)
        for s in range(0, O, 128):
            e = min(s + 128, O)
            np.left_shift(Wbf[s:e], np.uint32(16), out=bu[:e - s])
            y[s:e] = buf[:e - s] @ x
        return y
    err = np.max(np.abs(fbf() - ref)); ms = bench(fbf, reps)
    print(f"  bf16_tile128   {ms:8.3f} ms  {Wbf.nbytes/1e9/(ms/1000):6.1f} GB/s  err={err:.2e}")
    W16 = W.astype(np.float16)
    def f16(buf=buf):
        y = np.empty(O, dtype=np.float32)
        for s in range(0, O, 128):
            e = min(s + 128, O)
            np.multiply(W16[s:e], np.float32(1.0), out=buf[:e - s])
            y[s:e] = buf[:e - s] @ x
        return y
    err = np.max(np.abs(f16() - ref)); ms = bench(f16, reps)
    print(f"  f16_tile128    {ms:8.3f} ms  {W16.nbytes/1e9/(ms/1000):6.1f} GB/s  err={err:.2e}")

for s in [(1024, 2048), (4096, 2048), (8192, 2048)]:
    shape_run(*s)
