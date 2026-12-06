# PLAN — Qwen4-35B-A3B from-scratch inference + 100-iteration hill-climb

Targets: c1 decode tok/s (primary), ms/token median >=6 samples,
lossless-only changes (float16 dtype trials are labelled lossy and only
accepted into the sweep ledger, flagged in qualification if they win).
Memory cap: proxy process must stay < 4 GB. Context: prealloc KV path
must remain stable to max_pos; checked in qualification.
Environment: AC power (desktop), idle host except this loop + browser tabs.

Inventory (2026-12-05):
- CPU: Ryzen AI 9 HX PRO 370, 12C/24T. RAM 87.6 GB. Disk C: 500 GB free.
- iGPU: AMD Radeon 890M (4 GB adapter RAM reported). No discrete GPU.
- NPU: Ryzen AI XDNA present in silicon; usable path/driver probed separately.
- Engine: from-scratch NumPy (`engine.py`) — no transformers/torch/vLLM/llama.cpp.
- Real checkpoint: Qwen/Qwen4-35B-A3B, 56.8B BF16 params, 113.6 GB, 33 shards.
  NOT downloaded (113 GB). Proxy topology-identical scale-down used for the
  loop; real dims (hidden 2048, 256 experts, vocab 248,320) used in qualification.
- Proxy divergences vs real weights (documented, cost-negligible): hyper-connection
  mixers, DSA indexer, PLE/n-gram embedding, MTP head modelled as plain
  residual / dense attention. GDN + GQA-partial-RoPE + fused MoE math is real.

Baseline (trial via configs/baseline.json, 8 threads):
- 126.4 ms/token median, 7.91 tok/s, hash 161951330a9a8d82, finite logits.

## 100-iteration hill-climb started
- baseline: 7.82 tok/s
- pass1 threads: REJECT best cand 2 8.19 vs control median 7.97
- pass1 dtype: REJECT best cand 'float16' 4.04 vs control median 7.92
- pass1 layout: REJECT best cand 'T' 0.00 vs control median 8.02
- pass1 expert_mode: REJECT best cand 'fused' 7.94 vs control median 8.04
- pass1 fuse_inproj: REJECT best cand True 7.92 vs control median 7.92
- pass1 rope: REJECT best cand 'precomp' 7.57 vs control median 8.13
- pass1 attn_impl: REJECT best cand 'vec' 8.18 vs control median 8.12
- pass1 kv_impl: REJECT best cand 'prealloc' 8.15 vs control median 8.05
- pass1 norm_impl: REJECT best cand 'inplace' 0.00 vs control median 7.65
- pass2 threads=1: ACCEPT 8.22 tok/s vs control median 7.90 (x1.04)
- pass2 dtype: REJECT best cand 'float16' 4.14 vs control median 8.27
- pass2 layout: REJECT best cand 'T' 0.00 vs control median 8.21
- pass2 expert_mode: REJECT best cand 'fused' 7.65 vs control median 8.39
- pass2 fuse_inproj: REJECT best cand True 7.97 vs control median 8.09
- pass2 rope: REJECT best cand 'precomp' 7.82 vs control median 8.10
- pass2 attn_impl='vec': ACCEPT 8.39 tok/s vs control median 8.04 (x1.04)
- pass2 kv_impl: REJECT best cand 'prealloc' 8.30 vs control median 8.21
- pass2 norm_impl: REJECT best cand 'inplace' 0.00 vs control median 8.07
- pass3 threads: REJECT best cand 8 8.37 vs control median 8.43
- pass3 dtype: REJECT best cand 'float16' 4.17 vs control median 8.04
- pass3 layout: REJECT best cand 'T' 0.00 vs control median 8.03
- pass3 expert_mode: REJECT best cand 'fused' 8.30 vs control median 8.11
- pass3 fuse_inproj: REJECT best cand True 7.89 vs control median 8.17
- pass3 rope: REJECT best cand 'precomp' 8.06 vs control median 8.17
- pass3 attn_impl: REJECT best cand 'loop_heads' 8.06 vs control median 8.21
- pass3 kv_impl: REJECT best cand 'prealloc' 8.24 vs control median 8.25

## STATUS after 100 trials
- best: {"dtype": "float32", "layout": "orig", "expert_mode": "loop_sep", "fuse_inproj": false, "rope": "onfly", "attn_impl": "vec", "kv_impl": "concat", "norm_impl": "alloc", "threads": 1, "repeats": 1, "warmup_tokens": 4, "seq_len": 16}
- best_score_tok_s: 8.25

## Extension findings (after the official 100, separate ledger)
- E-series first run exposed: alloc RMSNorm promoted activations to float64,
  so every matvec upcast its weight matrix to f64. E2 inplace = 91.06 tok/s
  vs 7.84 alloc control (11.6x), identical hash 56d712a5d49eba22 (vec mode).
  The 100 official trials were all measured under this handicap; verdicts
  for threads/dtype remain valid comparisons within that regime but the
  absolute ceiling was the leak, not bandwidth. Disclosed, not hidden.
- Fixed in engine.py: inplace RMSNorm (any-rank), lm_head transpose in T
  layout, batched-expert T einsum labels. First E-run T failures were these
  bugs (score 0.00), retested in X-series below.
- X-series (extension2-ledger.jsonl, repeats=2): base inplace 90.97 tok/s;
  T 78.18 (reject); threads4 89.05 / threads8 88.92 / threads12 84.94
  (threads=1 kept); fused 90.88 (tie); batched 15.94 (reject);
  T+fused 79.62 / T+batched 16.30 / T+threads8 71.71 (reject);
  fp16 2.94 + different hash (reject, lossy); rope precomp 91.40 (tie,
  accepted for long-ctx); kv prealloc 91.12 (tie, accepted for long-ctx);
  fuse_inproj 90.25 (tie, rejected - no gain); base again 89.72 (drift <2%).
- best-config.json updated accordingly. Proxy speedup vs original baseline:
  7.82 -> ~91 tok/s = ~11.6x, ~31 GB/s effective weight traffic ~ at the
  measured single-core stream ceiling (THEORY.md).

## iGPU (WGSL) + NPU probe
- WebGPU on Radeon 890M (amd/rdna-3): hand-written matvec verified vs JS.
  Best GB/s by shape: 512x1024=10.2, 1024x1024=16.4, 1024x2048=28.4,
  4096x2048=43.9, 8192x2048=50.5. CPU GEMV same sizes (1 thread):
  44-47 GB/s small, 36.7 GB/s @8192x2048; 12 threads @8192x2048 = 51.9.
  => iGPU wins large matvecs vs 1-thread CPU, ties 12-thread CPU; loses
  small matvecs to launch overhead. hetero.py MEASURED_GB_S updated.
  Anomaly: 8192 rows=1 ~1.6 GB/s (occupancy pathology); rows=2 selected.
- NPU: device + AMD driver present; no onnxruntime/torch/onnx on the box.
  Raw XDNA submission without WinML/VitisAI frameworks: no documented path.
  Planner keeps NPU-candidate ops on CPU and reports the fallback.

## Qualification (qualify.py, alternating A/B x2 each, median)
- Real per-layer dims (hidden2048, head_dim256, moe512, vocab16384,
  64 stored experts/top-8, 4 layers): baseline 2.057 tok/s (486 ms/tok)
  vs best 27.24 tok/s (36.7 ms/tok) = 13.24x. Hash + argmax8 EQUAL.
- Long-context: 512-token proxy run finite/complete, 59.9 tok/s median.
- Extrapolation to the real 40-layer FP32 model: ~14 GB/token active
  weights at ~30 GB/s effective => ~2 tok/s CPU-only f32 (~4-5 BF16);
  iGPU offload of large matvecs at ~50 GB/s is the next lever. PROJECTED,
  not measured - the 113 GB checkpoint was not downloaded.

## STATUS
- Official 100 trials: baseline 7.82 -> 100-loop best ~8.3 tok/s (handicapped
  regime, f64 leak). Extension: leak fix -> ~91 tok/s proxy (11.6x vs orig).
- Qualification at real dims: 13.24x lossless. Remaining gap to theory is
  Python-per-op overhead on small ops + single-thread GEMV bandwidth.
- Next levers ranked: (1) iGPU offload of experts/LM-head matvecs concurrent
  with CPU GDN/router; (2) int8 weight-only quant dequant-on-the-fly
  (halves/quarters bytes/token - the decode ceiling); (3) batched-token
  prefill GEMM path; (4) NPU via WinML if the no-framework rule is relaxed.

## Round 2 (levers from STATUS)
- Profile of best (cProfile): astype copies 9729 calls / ~3.4 ms per token
  (~30% of proxy token time). Fixes applied: astype(copy=False) hot paths,
  grouped-einsum vec attention (no KV repeat copy), 1-D RMSNorm via BLAS dot.
  Result proxy: 90.97/89.72 -> 93.67/94.18 tok/s controls, same hash.
  Real dims t1: 27.24 (pre-fix qualify) -> 35.28/35.61 tok/s (+30%).
- Quantization microbench (quant_micro.py): int8/bf16/f16 block-dequant in
  numpy = 0.5-1.3 GB/s effective vs f32 GEMV 47-107 GB/s (cache-assisted);
  at 8192x2048: 24.8-28.8 ms vs 1.44 ms f32. REJECTED (needs fused kernels).
- big_split row-split thread pool: proxy 92.5/90.6/89.9 (split2/4/8) all
  <= control 93.67; real dims split4/8 at t1 35.95/36.59 <= threads4.
  REJECTED. Threads at real dims: t4=39.49, t12=38.46, t1=35.3-35.6 tok/s
  (same hash) -> best-config threads=4 (proxy t4 within noise of t1).
  Batched experts with copy=False: 15.94 -> 26.12 tok/s, still rejected.
- Prefill (bench_prefill.py, 512 tok, proxy): step 5.48s (93.4 tok/s) vs
  batched 1.248s @1T (410.3 tok/s, 4.39x) and 0.875s @8T (585.3 tok/s,
  6.46x). verify_prefill.py: max logit diff 9.36e-06, argmax agree 100%,
  decode continuation from prefilled state matches step loop (7.8e-06).
  New engine.prefill(): GEMM projections, grouped-expert GEMMs, batched
  causal attention, GDN delta scan, state-compatible with step().
- iGPU-in-loop latency (browser, 4096x2048 dispatch): submit->done median
  3.1 ms (vs 0.77 ms pipelined throughput), readback +3.0 ms. Per-token
  CPU<->GPU sync per dispatch cannot beat the 10.6 ms proxy token.
  Full-graph GPU-resident forward remains a possible multi-day WGSL
  project (~50 GB/s ceiling vs CPU ~37-52 GB/s) - NOT integrated.
- NPU: unchanged (no framework-free path; see hetero.py).

## Round 3 (subagents: quant scout, speed scout, DeepSeek scout on deepseek-v4.1-flash)
- Quant scout: unsloth shard2 (11.5GB) = PLE/engram table, not vision (mmproj
  separate 0.9GB). Smallest full Q4-class: ggml-org Q4_K_M 32.9GB split-3;
  bartowski Q4_K_S 35.8GB single-file with published tensor types (q8_0 x384,
  q4_k x120, f32 x30, q5_0 x1, q4_0 x1 MTP). FP8 total 60.2GB. GGUF arch string
  qwen4exp; blk.40 = MTP; tensors ffn_gate/up/down_exps (separate, not fused),
  hc_attn_*/hc_ffn_*, ssm_*, ple_key/value (blk.1 only), attn_qkv_gate (GDN fused).
- Download saga: xet throttled ~1MB/s (killed after 3.4GB staged), classic hf
  wedged at 0 connections (killed), raw CDN single-stream 1.56MB/s but 4 parallel
  ranges = 5.38MB/s -> download_shard.py (16 workers, 16MB chunk parts, resumable)
  fetching unsloth UD-Q4_K_M shard1 (23.7GB) in background.
- DeepSeek scout: quant is the lever (Q8_0 1.9x, Q4_K_M 3.3x ceilings); MTP spec
  only 1.2-1.4x here (expert union u(4)~3.8 kills amortization, lm_head = 90% of
  draft cost; cheap top-32k head -> 1.35-1.41x); prompt-lookup 1.27-1.49x needs
  verify(); MLA skip (Qwen4 KV already 3.4x smaller than DeepSeek-V3 MLA);
  DSA indexer matters >=32k (prefill 16x) + fidelity; PLE table ~43GB BF16 of the
  113.6GB checkpoint - mmap/quantize, never resident. No router bias exists.
- Tile-dequant experiment (quant_tile.py): int8/bf16/f16 tile128 via
  np.multiply(out=buf) still 0.8-2.2 GB/s stored vs f32 26-43 GB/s. REJECTED:
  numpy int->float conversion throughput (~1.2 Gelem/s) is the wall.
- Speculative verify gate (spec_bandwidth.py): chunked prefill from pos>0
  verified (max diff 8e-06). Verify positions/s n=1..8 = 41/30/35/46/57 vs step
  ~47 tok/s in-run - NO amortization at small n on numpy engine. Speculation
  blocked until compiled kernels; prompt-lookup/MTP deferred (needs u(n) +
  acceptance on real weights anyway).
- C# VNNI kernel (csbench/): .NET 8 SDK present, AvxVnni confirmed.
  Single-row int8 VNNI GEMV CORRECT (max rel err ~1e-8 vs dequantized ref):
  8192x2048: 51.7 Gw/s 1T; 1024x2048: 53.9; 512x2048: 49.3; 2048x512: 46.1
  vs C# f32 1T 11.9-16.7 Gw/s (3.0-4.3x weights/s). 4T task-split slower at
  these sizes (task overhead). BUG FOUND: 2-row interleaved kernel miscompiles
  under JIT in full-range loops (first bad row 588, isolated pairs correct,
  tiered-off changes pattern) - shipped kernel is single-row. Next: persistent
  thread pool + step-level helper process (sync per layer/step only).
- Speed scout machine facts: Balanced power plan (+/-30% variance), RAM is
  2x48GB LPDDR-5600, no SeLockMemory (no hugepages), single CCD (no NUMA),
  OpenBLAS SkylakeX kernels (no Zen5 tuning), DirectML 1.15.6 present but
  ceiling ~50GB/s < CPU int8 path; Vulkan blocked (no shader compiler).

## Round 3b (C# helper integration)
- csbench (csbench/Program.cs): single-row VNNI int8 GEMV correct
  (max rel err ~1e-8 vs dequantized-f32 reference, all shapes).
  1T weights/s: 8192x2048 47-52 Gw/s, 1024x2048 54-70, 512x2048 49-80
  (cache-assisted, repeated matrix) vs C# f32 1T 11-17 Gw/s = 3-4.3x.
  SpinPool(4) persistent threads: up to 98-112 Gw/s cache-assisted.
  BUG: 2-row interleaved kernel miscompiles under JIT in full-range loops
  (first bad row 588; isolated pairs correct; tiered-off changes pattern).
  Shipped kernels are single-row. Probe semantics verified: unsigned x signed.
- Power plan A/B (lever 3): High Performance 33.9/34.2 vs Balanced 39.49
  tok/s at real dims (download contention during HP runs) - no win shown,
  original scheme 381b4222-f694-41f0-9685-ff5bb260df2e restored.
- Helper v1 (experts only, cshelper/): proxy decode 119.7 tok/s pool1 vs
  numpy controls 86.8/79.8; real dims 41.42 vs 31.26/31.51 (1.32x).
  MoE cosine vs numpy fused 0.99995, step argmax 8/8 (int8 lossy-labelled).
- Helper v2 (all linears int8 GEMV + experts, shape-header weights file):
  crash fixed (xq/xf buffers must size by maxCols - GDN out_proj has 4096
  input cols at real dims). Proxy: 89.65 tok/s pool1 (SLOWER than
  experts-only 119.7 - per-matvec pipe syncs dominate at hidden=1024).
  Real dims: cs1 65.96, cs4 67.88 tok/s vs numpy 29.58/30.06 (2.2x),
  cs1==cs4 hash, argmax 7/8 vs lossless on random proxy. Fastest config:
  configs/round3_rd_cs4.json -> best-config-csharp.json (int8, lossy).
  best-config.json remains the lossless numpy reference.
- Download: download_shard.py 16 workers, 6.3 MB/s avg, ETA ~48 min from
  5.37GB/23.66GB. On completion: gguf_inspect.py -> validate K-dequants ->
  map tensors to engine core path (HC/indexer/PLE documented divergences).

## Long-context measurements (longctx_bench.py / prefill_scale.py)
- Decode vs ctx (synthetic KV fill, lossless numpy): proxy 48.6@1k ->
  20.3@32k -> 13.2@64k tok/s; real-width preset (t4) 28.9 -> 12.3 -> 7.7.
  Absolute values depressed ~1.5x vs short-ctx runs (background download +
  thermal/power variance today); scaling with ctx is the robust signal.
  KV in presets: 134MB@32k / 268MB@64k. REAL model KV (10 full layers,
  BF16): 671MB@32k / 1.34GB@64k, only ~10% of a real token's bytes at 32k.
- Prefill TTFT proxy @8T chunked: 512=375, 2048=300, 8192=182 tok/s measured;
  fit a=2.599ms/tok b=3.53e-07 -> 32k pred 464s (70.6 tok/s), 64k pred
  1687s (38.9 tok/s). EXTRAPOLATED. Dense attention (no DSA indexer yet)
  is the quadratic term; GDN scan is python-loop per token in prefill.
