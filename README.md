# Qwen4-35B-A3B — from-scratch, heterogeneous inference (CPU + iGPU + NPU-probed)

Hand-written inference. No transformers / torch / vLLM / llama.cpp / ONNX Runtime.
Only NumPy BLAS (CPU GEMV) + a hand-written WGSL shader (iGPU) are used as
numerical primitives; all model math is implemented in `engine.py`.

## What exists
- `engine.py` — RMSNorm, partial RoPE (theta=1e7, factor 0.25), GQA full
  attention (16Q/2KV heads, head_dim 256 in real dims), Gated-DeltaNet linear
  attention (recurrent delta rule, depthwise conv1d history), fused MoE
  (256 experts in the real model, top-8 router softmax, shared expert,
  SwiGLU), LM head. KV cache (concat or prealloc) + GDN state cache.
- `bench_one.py` — one-config benchmark (median ms/token, >=12 samples,
  deterministic teacher-forced sequence, greedy argmax hash).
- `run_100.py` — 100-iteration hill-climb: control->candidates->control per
  dimension, >3% acceptance over both controls. Ledger: `ledger.jsonl`.
- `webgpu-bench.html` — hand-written WGSL matvec for the Radeon 890M iGPU
  (open with `?bench=1` in the in-app browser; sweeps workgroup/rows).
- `hetero.py` — device placement planner (CPU/iGPU/NPU) with measured-based
  fallbacks (see limitations).
- `inspect_weights.py` — real checkpoint tensor inventory from the safetensors
  index (1466 tensors, 33 shards, 113.6 GB).

## Heterogeneous split (this machine: Ryzen AI 9 HX PRO 370)
- CPU (12C/24T): GDN recurrence, router, norms, RoPE, attention scores.
- iGPU (Radeon 890M, RDNA): large dense matvecs — MoE experts, LM head,
  projections — placed only where measured WGSL GB/s beats CPU GEMV.
- NPU (XDNA, present + AMD driver): PROBED ONLY. On Windows its documented
  access is Windows ML / VitisAI EP (existing frameworks, excluded by the
  brief); there is no onnxruntime installed and no raw submission API used.
  Dispatcher assigns NPU-candidate ops (router/gating) to CPU and says so.

## Run
```
python bench_one.py --config configs/baseline.json   # 8 threads via env OMP_NUM_THREADS=8
python run_100.py                                    # the 100-iteration climb -> ledger.jsonl + best-config.json
python qualify.py                                    # real-dims A/B + equivalence + 512-token gate
```

## Real weights (not downloaded here)
`hf download Qwen/Qwen4-35B-A3B --local-dir ./model-full`  # 113.6 GB, 33 shards
Text-only execution needs the language_model subset; the vision tower is
skipped for text prompts. See LIMITATIONS in the final report: hyper-connection
mixers, the DSA indexer, PLE/n-gram embedding and the MTP head are inventoried
in the real weights but modelled as plain residual/dense attention in the
proxy engine — the speed loop (dominated by MoE/attention matvecs) transfers,
bit-exact real-checkpoint logits do not. Do not claim otherwise.
