# THEORY — ceilings first (measured, not spec-sheet)

Machine: AMD Ryzen AI 9 HX PRO 370 (Radeon 890M iGPU, Ryzen AI NPU),
12 cores / 24 threads, 87.6 GB RAM, no discrete GPU.

Measured on this machine:
- FP32 GEMM 2048^3 x20, 8 threads: **350.6 GFLOP/s**
- Stream add (512 MB, single-thread numpy): **32.2 GB/s** effective
  (read+write counted). Multi-thread stream bandwidth is higher; the
  thread sweep in the 100-iteration loop finds the practical value.

## Real Qwen4-35B-A3B (text path), decode ceiling
Bytes/token (BF16) ~= active experts+dense 3B params x 2 B = 6.0 GB
  + LM head 248,320 x 2,048 x 2 B = 1.02 GB
  + KV read at 4k ctx (10 full layers x 2 KV heads x 256 dim x 2 (K+V) x 2 B x 4096) ~= 0.08 GB
  ~= **7.1 GB/token**
- ceiling @32 GB/s  = ~4.5 tok/s
- ceiling @90 GB/s  = ~12.7 tok/s (if multithread stream approaches LPDDR5X rates)
FP32 in our from-scratch engine doubles bytes (~14 GB/token): ~2.3-6.4 tok/s ceiling.
Prefill compute ceiling: 2 x 3B = 6 GFLOP/token; at 50% of measured GEMM peak
(175 GFLOP/s) ~= **29 tok/s** compute-bound floor (before attention/overhead).

## Proxy used for the 100-iteration loop
Topology-identical scale-down (hidden 1024, 8 layers LLLF x2, 16 experts
top-8, moe_inter 256, vocab 8192, GDN linear + GQA full attention).
Active ~= 52M params/token => ~0.21 GB/token FP32 read.
Ceiling @32 GB/s ~= 150 tok/s; observed baseline 7.9 tok/s (126 ms/token)
means the naive path is ~95% Python/BLAS-call overhead, not bandwidth —
which is exactly what the loop attacks. Absolute real-model tok/s is
projected from the bandwidth ceiling above, NOT claimed from the proxy.
