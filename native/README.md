# native/ — from-scratch C++ quantized GEMV kernels

Hand-written C++17 kernels (stdlib + x86 intrinsics only; no ggml/llama.cpp/
ONNX linking) for the GGUF shard in `../quant-q4k/`. Block layouts are copied
from `../gguf_reader.py` and were validated against its `_dequant_raw` on
random blocks before writing the C++ (all six quantized types matched exactly).

> **Status on this host: uncompiled / unrun.** A compiler search (2026-12-06)
> found **no** `cl`, `clang`, `gcc`/`g++`, `zig`, `rustc`/`cargo`, `cmake`, or
> `ninja` — PATH, `%LOCALAPPDATA%\Microsoft\dotnet` (only `dotnet.exe`),
> `C:\Program Files\Microsoft Visual Studio` (absent, no `vswhere`), scoop
> shims/apps (no compiler app), `%USERPROFILE%\.cargo\bin` (absent), and WSL
> Ubuntu 24.04 (`/usr/bin/gcc*`, `clang*`, `cmake` all absent). Nothing was
> installed (a background generation sweep was running). Build it with the
> commands below; `--selftest` is the acceptance check. Do not treat any
> number in this README as a measured native result.

## Files

| File | Contents |
|---|---|
| `gguf_min.hpp` | Minimal GGUF header parser mirroring `gguf_reader.py`: magic/version, KV skipping (all value types 0–12, arrays/strings recursed), `general.alignment` capture, tensor table (name/dims/type/offset), `data_start` align-up. `dims_ggml` = stored innermost-first; `shape` = reversed PyTorch order. Bounds-checked; header-only read (≤64 MiB front of file, like `inventory()`). |
| `quant_kernels.hpp` | Scalar reference dequantizers + fast GEMV for F32/F16/BF16/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS. |
| `gemv_bench.cpp` | `--selftest`, `--list <gguf>`, and one-tensor bench (see below). |
| `CMakeLists.txt` | MSVC `/O2 /arch:AVX2` (option `QK_MSVC_AVX512`), GCC/Clang `-O3 -march=native` (option `QK_NATIVE_ARCH=OFF` for baseline). Registers the self-test with CTest. |

## Build

Windows (VS2022 generator, from this directory):

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release
.\build\Release\gemv_bench.exe --selftest
```

or directly with `cl` (Developer Command Prompt):

```bat
cl /O2 /arch:AVX2 /std:c++17 /EHsc /W4 gemv_bench.cpp /Fe:gemv_bench.exe
gemv_bench.exe --selftest
```

Linux:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/gemv_bench --selftest
ctest --test-dir build
```

Bench one real tensor (reads only the first `rows` GEMV rows of that tensor;
default cap 1024 rows; leading dims are flattened into rows, last dim = cols):

```powershell
.\build\Release\gemv_bench.exe --list ..\quant-q4k\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
.\build\Release\gemv_bench.exe ..\quant-q4k\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf blk.0.ffn_down_exps.weight 512
```

Notes on the VNNI path: with GCC/Clang `-march=native` on this Zen 5 machine
the build should define `__AVXVNNI__`/`__AVX512VNNI__` and select the int path
(runtime CPUID + XCR0 checks still gate execution). MSVC needs
`/arch:AVX512` (CMake option above) and a toolchain defining `__AVXVNNI__`;
if neither macro is defined the kernels silently use the exact AVX2 FMA path.
`-DQK_FORCE_EXACT_FMA=ON` forces the exact path on any build.

## Why fused dequantize-dot (the measurements this is responding to)

Decode is a sequence of GEMVs: every weight byte is read once per token, so
the ceiling is stored-bytes/s, not FLOPs. The earlier from-scratch attempts
lost on *conversion throughput*, not bandwidth (PLAN.md rounds 2–3):

- NumPy block dequantization measured **0.5–1.3 GB/s** effective (tile-128
  variants 0.8–2.2 GB/s stored) vs 47–107 GB/s for a plain f32 GEMV
  (cache-assisted); at 8192×2048 the quant path took 24.8–28.8 ms vs 1.44 ms
  for f32. Root cause identified there: NumPy int→float conversion throughput
  (~1.2 Gelem/s) is the wall — every element pays a separate vector-convert
  pass over a materialized intermediate.
- The C# float-convert Q4 path was likewise slower than plain f32 GEMV.
- The C# int8 VNNI kernel (`../csbench`) was the exception that proved the
  rule: single-row integer GEMV was **correct** (max rel err ~1e-8 vs the
  dequantized reference) at **46–54 Gw/s, 1 thread** (≈3–4.3× f32 by
  weights/s), because it never converts weights to float at all — one
  `MultiplyWideningAndAdd` does 32 MACs. Its 2-row interleaved variant
  miscompiled under the .NET JIT (correct on isolated pairs, first bad row
  588 in full-range loops); that is a JIT bug, not an algorithm bug, but it
  is why these native kernels stay single-row-per-dot and why the bench
  verifies *all* requested rows, not samples.

So the native design applies scale **after** the integer dot, per 32-element
segment, and never materializes a float weight matrix:

1. Quantize the activation vector to int8 **once per GEMV call** (`O(cols)`
   work, amortized over `rows` — negligible for rows ≥ 512, the decode shapes
   here). Unsigned offset form `xq+128` matches `dpbusd` operand order.
2. Per row × superblock × segment: unpack nibbles/codebook to centered int8
   in a 32-byte stack buffer (cache/register resident), compute the segment
   weight-sum while unpacking, then one `dpbusd` (32 MACs) + the
   `−128·wsum` correction.
3. Accumulate in float per segment: `y += dd·(dot·sx) + offset·(segsum·sx)`,
   where `offset` folds the K-quant min term (below). Per-segment float
   accumulation makes i32 overflow impossible (max |dot| ≈ 5·10⁵ per segment).

When no VNNI intrinsics are compiled in, the same segment unpack feeds an
AVX2 FMA loop (`_mm256_fmadd_ps`, or mul+add without FMA) — still fused, still
no f32 matrix, and exact w.r.t. the float reference.

## Kernel layout ↔ `gguf_reader.py`

Segment model: `dequant = dd · w_signed + offset`, with `w_signed` the centered
int8 from `unpack_seg_i8`. This is algebra, not approximation — expanding it
gives the python formulas exactly.

| Type | Block (elems×bytes) | Layout (byte offsets) | Segment | dd / offset |
|---|---|---|---|---|
| F32 | 1×4 | raw f32 | — | — |
| F16 | 1×2 | raw f16 | — | — |
| BF16 | 1×2 | raw bf16 (`bits<<16`) | — | — |
| Q8_0 (`typ==8`) | 32×34 | `d:f16@0`, `q:i8[32]@2` | 32 | dd=d, off=0, w=q |
| Q4_K (`typ==12`) | 256×144 | `d@0, dmin@2, scales[12]@4, qs[128]@16` | 8×32 | dd=d·sc, off=8·dd−dmin, w=q−8 |
| Q5_K (`typ==13`) | 256×176 | `d@0, dmin@2, scales[12]@4, qh[32]@16, qs[128]@48` | 8×32 | dd=d·sc, off=16·dd−dmin, w=q−16 |
| Q6_K (`typ==14`) | 256×210 | `ql[128]@0, qh[64]@128, scales i8[16]@192, d@208` | 16×16 | dd=d·scaleᵢ₈, off=0, w=q−32 |
| IQ4_NL (`typ==20`) | 32×18 | `d@0, qs[16]@2` (low nibbles = elems 0–15, high = 16–31) | 32 | dd=d, off=0, w=kvalues[idx] |
| IQ4_XS (`typ==23`) | 256×136 | `d@0, scales_h:u16@2, scales_l[4]@4, qs[128]@8` | 8×32 | dd=d·((sl\|sh≪4)−32), off=0, w=kvalues[idx] |

Details that must not drift from the python:

- Q4_K/Q5_K subblock scales use `_k_scale_min`: for `A=scales[0..3]`,
  `B=scales[4..7]`, `C=scales[8..11]`: `sc[0..3]=A&63`,
  `sc[4+i]=(C[i]&15)|((A[i]>>2)&48)`, same pattern for `mn` from `B`.
- Q4_K segment `s`: bytes `16+(s/2)·32 … +31`, low nibbles if `s` even else
  high nibbles (python `reshape(n,-1,1,32) >> [0,4]` then flatten).
  Q5_K is identical over the `qs@48` region, OR-ing in bit `s` of `qh[i]`
  at byte `16+i` as the 16s nibble.
- Q6_K is the subtle one (python does two reshaped nibbles/bit extractions
  then `reshape(n,16,16)`). `TraitsQ6_K::q6k_q` encodes exactly that:
  element `e`, `chunk=e/32`, `within=e%32`, `a=chunk/4`, `rem=chunk%4`:
  low nibble from `ql[a·64 + (rem/2)·32 + within] >> 4·(rem/2)`, high 2 bits
  from `qh[128 + a·32 + within] >> 2·rem`, value `(ql | qh≪4) − 32`,
  scale `d · (i8)scales[e/16]`.
- IQ4_XS segment `s`: bytes `8+s·16 … +15`, low nibbles = elems 0–15 of the
  segment, high = 16–31. `sh[s]=(scales_h>>(2s))&3`,
  `sl[s]=(scales_l[s/2]>>(4·(s%2)))&15`.
- Codebook (both IQ4 types): `{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}`.

Two formulations are kept deliberately separate: the scalar reference
(`dequant_row`, element loops mirroring the python) and the fast segment
unpack (`unpack_seg_i8`/`unpack_seg_f32`). `--selftest` cross-checks them on
random raw blocks for every type, including a partial-tail-block case
(`cols % epb != 0`, handled by exact-float dot over the live tail).

## Numerical tolerance

- **Exact path (AVX2 FMA / scalar):** matches `gemv_ref` to float
  reassociation error only — expect scaled error ≲1e-5, tolerance 1e-3.
- **VNNI int path:** *exact* w.r.t. int8-quantized activations (integer dot is
  exact per segment; only the per-segment float scaling/accumulation order
  differs). Vs the exact-float reference the error is the activation
  quantization error: with `sx = max|x|/127`, each element is off by ≤ sx/2,
  so `|Δy| ≤ (sx/2)·Σ|wᵢ|` (worst case; typically ≈0.2–0.5% relative on
  random data for cancellation-heavy dots). This makes the VNNI path
  **lossy-labelled** in the same sense as the cshelper int8 config — it
  changes logits at the ~1e-3 level, like `csbench` (which compared against
  quantized activations and reported ~1e-8). Use `QK_FORCE_EXACT_FMA` for
  bit-reproducible lossless runs.
- Self-test/bench avoid conflating the two: the test activation is on an
  exact int8 grid with pinned `max|x|`, so activation quantization is the
  identity there and a failure means a kernel bug, not quantization noise.
  Both paths are then held to the 1e-3 *scaled* tolerance
  (`max|Δy| / max(1, max|y_ref|)`).

## Rust port sketch (not built — no `rustc`/`cargo` on this host)

The same kernels port mechanically; do it in this order:

1. **Scalar first.** Translate `dequant_row` element loops to safe Rust
   (`u8` slices, `f32::from_bits` for bf16, manual half→float). Add
   `cargo test` vectors generated from `gguf_reader._dequant_raw` on random
   blocks (the exact validation done for the C++ formulas above). This step
   needs no intrinsics and no `unsafe` beyond raw slices.
2. **Segment dot.** Wrap the VNNI dot behind a private `unsafe fn` with
   `#[target_feature(enable = "avx2,fma", ...)]` (add `"avxvnni"` /
   `"avx512vnni,avx512f"` variants where the toolchain's `core::arch::x86_64`
   exposes `_mm256_dpbusd_epi32` / `_mm512_dpbusd_epi32` — check your rustc;
   these intrinsics have historically been behind unstable stdarch features,
   so expect to gate on nightly or use the AVX2 widening fallback below).
   Runtime-select with `is_x86_feature_detected!("avx2")` etc., exactly like
   the C++ CPUID checks. The body is a transliteration: load `xu`/`w` via
   `_mm256_loadu_si256`, `_mm256_dpbusd_epi32(zero, …)`, horizontal add
   (`_mm256_extracti128_si256` + shuffles), subtract `128 * wsum`.
3. **AVX2 fallback.** Without VNNI, widen segment bytes to `i16`
   (`_mm256_cvtepi8_epi16` on halves) and use `_mm256_madd_epi16` against a
   pre-widened activation `i16` buffer — no saturation risk, unlike
   `_mm256_maddubs_epi16` (u8×s8→i16 pair sums can saturate).
4. **ABI.** Expose plain functions with the C signatures in "Wiring into the
   engine" below (`extern "C"`, raw pointers, `i32` dims) so Python `ctypes`
   and C# P/Invoke work unchanged whichever language the kernel is in.
   Keep the safe API as thin owned-slice wrappers in a `kernels` module and
   confine `unsafe` to the target-feature functions, each with a
   `// SAFETY:` note naming the feature check that gates it.

## Wiring into the Python/C# engine (next step, not done here)

Suggested stable C ABI (add as a shared-library target when wiring):

```c
// type_id uses gguf_reader.py ids (F32=0, F16=1, Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_NL=20, IQ4_XS=23, BF16=30)
int qk_gemv    (int type_id, const uint8_t* W, const float* x, float* y, int32_t rows, int32_t cols);
int qk_gemv_ref(int type_id, const uint8_t* W, const float* x, float* y, int32_t rows, int32_t cols); // validation
```

- **Python:** `ctypes.CDLL("gemv_native.dll")`, pass
  `arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))` for `x`/`y` and a
  `ctypes.c_void_p` from a `numpy.memmap` row slice for `W` (copy only the
  rows you need — never the 23.7 GB shard). Row-range calls for threading
  need no new API: offset the weight pointer by `r0 * row_bytes`.
- **C#:** `[LibraryImport]` with `unsafe byte*`/`float*`, pinned arrays via
  `fixed`. Replace the cshelper pipe protocol's per-call serialization with
  direct calls for large GEMVs; keep single-row-per-dot (no 2-row interleave
  in v1) until a >10k-row verification passes.
- **Threading:** split rows across caller-owned threads; the VNNI scratch
  (quantized activations, segment sums) is `thread_local`, so concurrent
  calls on different threads are safe, but nested calls on one thread are
  not. A persistent spin pool (like cshelper's) avoids per-GEMV task overhead.
- **Acceptance sequence:** (1) `--selftest` green; (2) bench one real tensor
  per type vs `gguf_reader.read_rows` in Python on identical `x`, all rows
  checked; (3) proxy step hash vs the numpy engine (exact path) and vs the
  int8-labelled hash (VNNI path); (4) only then enable in `real_engine.py`.

## Risks / open items

- **Uncompiled.** The intrinsics paths (`_mm256_dpbusd_epi32`,
  `_mm512_dpbusd_epi32`, `_mm256_cvtph_ps`, `_xgetbv`) have three different
  homes (MSVC `<intrin.h>` vs GCC/Clang `<immintrin.h>`/`<cpuid.h>`) and
  macro names vary by compiler version. First build will likely need small
  fixes; the scalar/AVX2 paths are the low-risk core.
- Activation-quantization lossiness on the VNNI path (above) — engine-level
  decision, must be labelled like the cshelper int8 config was.
- Thread-local scratch grows to `cols` per thread and is never shrunk; fine
  for decode GEMVs, note it if tiny GEMVs are called from many threads.
- `gemv_generic_fma` unpacks each segment through a 32-float stack buffer
  (compiler usually keeps it in registers; MSVC may spill to stack). A
  shuffle-based nibble→float AVX2 unpack is the known next optimization if
  the FMA path ever becomes the shipping path.
- Header parse caps at the first 64 MiB (mirrors the python inventory);
  GGUF v1 rejected; little-endian host assumed for the F32 memcpy path
  (all targets here are LE).
