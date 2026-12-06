// quant_kernels.hpp -- from-scratch quantized GEMV kernels (header-only, C++17).
//
// Types: F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS.
// Block layouts mirror ../gguf_reader.py exactly (validated against its
// _dequant_raw on random blocks during development; see README.md).
//
// Two fast paths per quantized type:
//  * VNNI int path (when compiled for AVX-VNNI / AVX512-VNNI and the CPU has it):
//    activations are int8-quantized once per GEMV call, weights are unpacked
//    per 32-element segment into centered int8 on the stack, and the segment dot
//    uses _mm256/_mm512_dpbusd_epi32 (unsigned activation x signed weight, the
//    same operand convention validated in ../csbench). Scales/mins are applied
//    per segment in float. This path is exact w.r.t. the quantized activations
//    and differs from the exact-float reference only by activation quantization
//    (see README "Numerical tolerance"); define QK_FORCE_EXACT_FMA to disable it.
//  * AVX2/scalar float path: weights are dequantized per segment in
//    registers/stack (never a materialized f32 matrix) and FMA'd with x.
//    Matches the scalar reference to float reassociation error (~1e-6 rel).
// The scalar reference dequantize_row_* functions are the ground truth both
// paths are tested against (gemv_bench --selftest).
//
// GEMV contract: Wq holds `rows` rows, each row ceil(cols/epb) blocks packed
// contiguously (GGUF quant tensors have cols % epb == 0; a partial tail block
// is still handled by dequantizing it and dotting only the live elements).
// y[r] = sum_c dequant(Wq[r,c]) * x[c]. No full f32 weight matrix is ever built.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

// ---- compile-time feature macros (0/1, safe in #if) --------------------------
#if defined(__AVX2__)
#define QK_HAS_AVX2 1
#else
#define QK_HAS_AVX2 0
#endif
#if defined(__FMA__)
#define QK_HAS_FMA 1
#else
#define QK_HAS_FMA 0
#endif
#if defined(__F16C__)
#define QK_HAS_F16C 1
#else
#define QK_HAS_F16C 0
#endif
#if defined(__AVXVNNI__)
#define QK_HAS_VNNI256 1
#else
#define QK_HAS_VNNI256 0
#endif
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
#define QK_HAS_VNNI512 1
#else
#define QK_HAS_VNNI512 0
#endif

namespace qk {

// GGUF type ids (gguf_reader.py TYPE_NAMES / BLOCK).
enum QuantType : int {
    QT_F32 = 0, QT_F16 = 1, QT_Q8_0 = 8, QT_Q4_K = 12, QT_Q5_K = 13,
    QT_Q6_K = 14, QT_IQ4_NL = 20, QT_IQ4_XS = 23, QT_BF16 = 30
};

inline bool quant_block_info(int type_id, int& epb, int& bpb) {
    // (elements per block, bytes per block) -- gguf_reader.py BLOCK, for the
    // types implemented here. F32/F16/BF16 are 1-element "blocks".
    switch (type_id) {
        case QT_F32: epb = 1; bpb = 4; return true;
        case QT_F16: epb = 1; bpb = 2; return true;
        case QT_BF16: epb = 1; bpb = 2; return true;
        case QT_Q8_0: epb = 32; bpb = 34; return true;
        case QT_Q4_K: epb = 256; bpb = 144; return true;
        case QT_Q5_K: epb = 256; bpb = 176; return true;
        case QT_Q6_K: epb = 256; bpb = 210; return true;
        case QT_IQ4_NL: epb = 32; bpb = 18; return true;
        case QT_IQ4_XS: epb = 256; bpb = 136; return true;
        default: return false;
    }
}

// ---- scalar helpers -----------------------------------------------------------
inline uint16_t load_u16le(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}
inline int8_t load_i8(const uint8_t* p) {
    int8_t v;
    std::memcpy(&v, p, 1);
    return v;
}
inline float bits_to_float(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// IEEE binary16 -> binary32 (handles subnormals, inf, NaN payload shifted).
inline float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {  // subnormal: normalize mantissa
            int e = -14;
            while ((frac & 0x400u) == 0) { frac <<= 1; --e; }
            frac &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return bits_to_float(bits);
}
inline float bf16_to_float(uint16_t b) { return bits_to_float((uint32_t)b << 16); }

// Test/quantizer helper: float -> binary16 bits by truncation of the mantissa.
// Only meaningful for finite normal-range values (|f| >= 2^-14); used by the
// self-test quantizer, not by any kernel.
inline uint16_t float_to_half(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t frac = x & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    if (exp <= 0) return (uint16_t)sign;  // flush subnormal/zero (test values stay normal)
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (frac >> 13));
}

// Q4_K/Q5_K packed 6-bit subblock scales/mins: gguf_reader._k_scale_min.
// Input is the 12 scale bytes; A=s[0..3], B=s[4..7], C=s[8..11] in the python
// reshape(n,3,4) view. sc/mn each get 8 values (0..63).
inline void k_scale_min(const uint8_t* s, uint8_t* sc, uint8_t* mn) {
    for (int i = 0; i < 4; ++i) {
        uint8_t A = s[i], B = s[4 + i], C = s[8 + i];
        sc[i] = (uint8_t)(A & 0x3Fu);
        mn[i] = (uint8_t)(B & 0x3Fu);
        sc[4 + i] = (uint8_t)((C & 0x0Fu) | ((A >> 2) & 0x30u));
        mn[4 + i] = (uint8_t)((C >> 4) | ((B >> 2) & 0x30u));
    }
}
inline void k_super_scales(const uint8_t* blk, float* dd, float* dm) {
    float d = half_to_float(load_u16le(blk));
    float dmin = half_to_float(load_u16le(blk + 2));
    uint8_t sc[8], mn[8];
    k_scale_min(blk + 4, sc, mn);
    for (int i = 0; i < 8; ++i) {
        dd[i] = d * (float)sc[i];
        dm[i] = dmin * (float)mn[i];
    }
}

inline const int8_t* iq4_nl_kvalues() {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,   38,   53,   69,   89,  113};
    return kv;
}

// Per-segment dequant model used by the fast paths:
//   dequant(w_signed) = dd * w_signed + offset,  w_signed is the centered int8
//   unpacked by Traits::unpack_seg_i8 (e.g. Q4_K: w = q-8, offset = 8*dd-dm).
struct SegMeta {
    float dd;
    float offset;
};

// ---- runtime CPU detection (compile-time macros gate the intrinsics) ---------
struct CpuFeatures {
    bool avx2 = false, avx_vnni = false, avx512f = false, avx512_vnni = false;
    bool fma = false, f16c = false;
};
inline CpuFeatures detect_cpu_features() {
    CpuFeatures f;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    unsigned int leaf7_0_ebx = 0, leaf7_0_ecx = 0, leaf7_1_eax = 0;
    unsigned int ecx1 = 0;
    unsigned int max_leaf = 0;
#if defined(_MSC_VER)
    unsigned int regs[4] = {0, 0, 0, 0};
    __cpuidex((int*)regs, 0, 0);
    max_leaf = regs[0];
    if (max_leaf >= 1) { __cpuidex((int*)regs, 1, 0); ecx1 = regs[2]; }
    if (max_leaf >= 7) {
        __cpuidex((int*)regs, 7, 0);
        unsigned int max_subleaf7 = regs[0];
        leaf7_0_ebx = regs[1];
        leaf7_0_ecx = regs[2];
        if (max_subleaf7 >= 1) {
            __cpuidex((int*)regs, 7, 1);
            leaf7_1_eax = regs[0];
        }
    }
#else
    unsigned int a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid(0, &a, &b, &c, &d)) max_leaf = a;
    if (max_leaf >= 1 && __get_cpuid_count(1, 0, &a, &b, &c, &d)) ecx1 = c;
    if (max_leaf >= 7 && __get_cpuid_count(7, 0, &a, &b, &c, &d)) {
        unsigned int max_subleaf7 = a;
        leaf7_0_ebx = b;
        leaf7_0_ecx = c;
        if (max_subleaf7 >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d)) {
            leaf7_1_eax = a;
        }
    }
#endif
    unsigned long long xcr0 = 0;
    if ((ecx1 >> 27) & 1u) {  // OSXSAVE: XGETBV valid, check OS saves YMM/ZMM state
#if defined(_MSC_VER)
        xcr0 = _xgetbv(0);
#else
        xcr0 = __builtin_ia32_xgetbv(0);
#endif
    }
    const bool avx_os = (xcr0 & 0x6ull) == 0x6ull;          // XMM+YMM
    const bool avx512_os = (xcr0 & 0xE6ull) == 0xE6ull;     // +opmask/ZMM hi16/ZMM hi256
    f.fma = (((ecx1 >> 12) & 1u) != 0) && avx_os;
    f.f16c = (((ecx1 >> 29) & 1u) != 0) && avx_os;
    f.avx2 = (((leaf7_0_ebx >> 5) & 1u) != 0) && avx_os;
    f.avx_vnni = (((leaf7_1_eax >> 4) & 1u) != 0) && avx_os;         // AVX-VNNI (leaf7.1 EAX.4)
    f.avx512f = (((leaf7_0_ebx >> 16) & 1u) != 0) && avx512_os;
    f.avx512_vnni = (((leaf7_0_ecx >> 11) & 1u) != 0) && f.avx512f;  // AVX512_VNNI (leaf7.0 ECX.11)
#endif
    return f;
}
inline const CpuFeatures& cpu_features() {
    static const CpuFeatures f = detect_cpu_features();
    return f;
}
// Only true when the intrinsics were compiled in AND the CPU/OS support them.
inline bool use_vnni256() {
#if QK_HAS_VNNI256 && !defined(QK_FORCE_EXACT_FMA)
    return cpu_features().avx_vnni;
#else
    return false;
#endif
}
inline bool use_vnni512() {
#if QK_HAS_VNNI512 && !defined(QK_FORCE_EXACT_FMA)
    return !use_vnni256() && cpu_features().avx512_vnni;
#else
    return false;
#endif
}

enum class FastPath { ExactScalar, ExactAvx2Fma, Vnni256Int, Vnni512Int };
inline FastPath quant_fast_path() {
    if (use_vnni256()) return FastPath::Vnni256Int;
    if (use_vnni512()) return FastPath::Vnni512Int;
#if QK_HAS_AVX2
    return FastPath::ExactAvx2Fma;
#else
    return FastPath::ExactScalar;
#endif
}
inline const char* fast_path_name(FastPath p) {
    switch (p) {
        case FastPath::Vnni256Int: return "vnni256-int8act";
        case FastPath::Vnni512Int: return "vnni512-int8act";
        case FastPath::ExactAvx2Fma: return "avx2-fma-exact";
        default: return "scalar-exact";
    }
}

// ---- AVX2 helpers --------------------------------------------------------------
#if QK_HAS_AVX2
inline __m256 fmadd256(__m256 a, __m256 b, __m256 c) {
#if QK_HAS_FMA
    return _mm256_fmadd_ps(a, b, c);
#else
    return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
inline float hsum256_ps(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
inline int32_t hsum256_epi32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}
inline __m256i load_u8x32_as256(const uint8_t* p, int len) {
    if (len >= 32) return _mm256_loadu_si256((const __m256i*)p);
    __m128i lo = _mm_loadu_si128((const __m128i*)p);  // len==16: upper lanes zero
    return _mm256_inserti128_si256(_mm256_setzero_si256(), lo, 0);
}
#endif

// Segment dot for the VNNI path: sum_c w[c] * xq[c], where the caller supplies
// xu[c] = xq[c]+128 (unsigned). dpbusd computes sum xu*w; the signed dot is
// that minus 128*sum(w) -- the exact correction validated in ../csbench.
// len is Traits::seg_len (16 or 32). Falls back to a scalar signed dot when no
// VNNI intrinsics were compiled (generic_int is then never selected, but this
// keeps the function well-defined for every build).
inline int32_t dot_u8_s8(const uint8_t* xu, const int8_t* w, int len, int32_t wsum) {
#if QK_HAS_VNNI256
    __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), load_u8x32_as256(xu, len),
                                      load_u8x32_as256((const uint8_t*)w, len));
    return hsum256_epi32(acc) - 128 * wsum;
#elif QK_HAS_VNNI512
    __m512i zero = _mm512_setzero_si512();
    __m512i acc = _mm512_dpbusd_epi32(
        zero, _mm512_inserti64x4(zero, load_u8x32_as256(xu, len), 0),
        _mm512_inserti64x4(zero, load_u8x32_as256((const uint8_t*)w, len), 0));
    __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(acc), _mm512_extracti64x4_epi64(acc, 1));
    return hsum256_epi32(s) - 128 * wsum;
#else
    (void)wsum;
    int32_t d = 0;
    for (int i = 0; i < len; ++i) d += (int32_t)w[i] * ((int32_t)xu[i] - 128);
    return d;
#endif
}

// ---- per-type traits: scalar reference (element loops) + segment unpack -------
struct TraitsQ8_0 {  // f16 d, i8[32]; gguf_reader typ==8
    static constexpr int epb = 32, bpb = 34, seg_len = 32, segs_per_block = 1;
    static SegMeta seg_meta(const uint8_t* blk, int) {
        return SegMeta{half_to_float(load_u16le(blk)), 0.0f};
    }
    static void unpack_seg_i8(const uint8_t* blk, int, int8_t* w, int32_t* wsum) {
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) { int8_t v = load_i8(blk + 2 + i); w[i] = v; s += v; }
        if (wsum) *wsum = s;
    }
    static void unpack_seg_f32(const uint8_t* blk, int seg, float* out) {
        SegMeta m = seg_meta(blk, seg);
        int8_t w[32];
        unpack_seg_i8(blk, seg, w, nullptr);
        for (int i = 0; i < 32; ++i) out[i] = m.dd * (float)w[i] + m.offset;
    }
    static void dequant_row(const uint8_t* blk, int nb, float* out) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = blk + b * 34;
            float d = half_to_float(load_u16le(p));
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float)load_i8(p + 2 + i);
        }
    }
};

struct TraitsQ4_K {  // d, dmin, scales[12], qs[128]; 8 subblocks of 32; typ==12
    static constexpr int epb = 256, bpb = 144, seg_len = 32, segs_per_block = 8;
    static SegMeta seg_meta(const uint8_t* blk, int seg) {
        float dd[8], dm[8];
        k_super_scales(blk, dd, dm);
        return SegMeta{dd[seg], 8.0f * dd[seg] - dm[seg]};
    }
    static void unpack_seg_i8(const uint8_t* blk, int seg, int8_t* w, int32_t* wsum) {
        const uint8_t* qs = blk + 16 + (seg / 2) * 32;
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            int q = (seg % 2) ? ((qs[i] >> 4) & 0xF) : (qs[i] & 0xF);
            int8_t v = (int8_t)(q - 8);
            w[i] = v; s += v;
        }
        if (wsum) *wsum = s;
    }
    static void unpack_seg_f32(const uint8_t* blk, int seg, float* out) {
        SegMeta m = seg_meta(blk, seg);
        int8_t w[32];
        unpack_seg_i8(blk, seg, w, nullptr);
        for (int i = 0; i < 32; ++i) out[i] = m.dd * (float)w[i] + m.offset;
    }
    static void dequant_row(const uint8_t* blk, int nb, float* out) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = blk + b * 144;
            float dd[8], dm[8];
            k_super_scales(p, dd, dm);
            for (int e = 0; e < 256; ++e) {
                int seg = e / 32, i = e % 32;
                uint8_t byte = p[16 + (seg / 2) * 32 + i];
                int q = (seg % 2) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                out[b * 256 + e] = dd[seg] * (float)q - dm[seg];
            }
        }
    }
};

struct TraitsQ5_K {  // d, dmin, scales[12], qh[32], qs[128]; 8 subblocks; typ==13
    static constexpr int epb = 256, bpb = 176, seg_len = 32, segs_per_block = 8;
    static SegMeta seg_meta(const uint8_t* blk, int seg) {
        float dd[8], dm[8];
        k_super_scales(blk, dd, dm);
        return SegMeta{dd[seg], 16.0f * dd[seg] - dm[seg]};
    }
    static void unpack_seg_i8(const uint8_t* blk, int seg, int8_t* w, int32_t* wsum) {
        const uint8_t* qs = blk + 48 + (seg / 2) * 32;
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            int ql = (seg % 2) ? ((qs[i] >> 4) & 0xF) : (qs[i] & 0xF);
            int q = ql | ((((blk[16 + i] >> seg) & 1) << 4));
            int8_t v = (int8_t)(q - 16);
            w[i] = v; s += v;
        }
        if (wsum) *wsum = s;
    }
    static void unpack_seg_f32(const uint8_t* blk, int seg, float* out) {
        SegMeta m = seg_meta(blk, seg);
        int8_t w[32];
        unpack_seg_i8(blk, seg, w, nullptr);
        for (int i = 0; i < 32; ++i) out[i] = m.dd * (float)w[i] + m.offset;
    }
    static void dequant_row(const uint8_t* blk, int nb, float* out) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = blk + b * 176;
            float dd[8], dm[8];
            k_super_scales(p, dd, dm);
            for (int e = 0; e < 256; ++e) {
                int seg = e / 32, i = e % 32;
                uint8_t byte = p[48 + (seg / 2) * 32 + i];
                int ql = (seg % 2) ? ((byte >> 4) & 0xF) : (byte & 0xF);
                int q = ql | ((((p[16 + i] >> seg) & 1) << 4));
                out[b * 256 + e] = dd[seg] * (float)q - dm[seg];
            }
        }
    }
};

struct TraitsQ6_K {  // ql[128], qh[64], scales i8[16], f16 d; 16 subblocks of 16; typ==14
    static constexpr int epb = 256, bpb = 210, seg_len = 16, segs_per_block = 16;
    // Element e -> packed nibbles, mirroring the python reshape semantics:
    // ql rows (8x32) are [lo bytes0..31, lo 32..63, hi 0..31, hi 32..63, lo 64..95,
    // lo 96..127, hi 64..95, hi 96..127]; qh rows are [bits0-1 of bytes128..159,
    // bits2-3, bits4-5, bits6-7, bits0-1 of 160..191, ...]. chunk=e/32 picks the row.
    static int q6k_q(const uint8_t* blk, int e) {
        int chunk = e / 32, within = e % 32;
        int a = chunk / 4, rem = chunk % 4, bbit = rem / 2, chalf = rem % 2;
        int ql = (blk[a * 64 + chalf * 32 + within] >> (bbit * 4)) & 0xF;
        int qh = (blk[128 + a * 32 + within] >> (2 * rem)) & 0x3;
        return (ql | (qh << 4)) - 32;
    }
    static SegMeta seg_meta(const uint8_t* blk, int seg) {
        float d = half_to_float(load_u16le(blk + 208));
        return SegMeta{d * (float)load_i8(blk + 192 + seg), 0.0f};
    }
    static void unpack_seg_i8(const uint8_t* blk, int seg, int8_t* w, int32_t* wsum) {
        int32_t s = 0;
        for (int j = 0; j < 16; ++j) {
            int8_t v = (int8_t)q6k_q(blk, seg * 16 + j);
            w[j] = v; s += v;
        }
        if (wsum) *wsum = s;
    }
    static void unpack_seg_f32(const uint8_t* blk, int seg, float* out) {
        SegMeta m = seg_meta(blk, seg);
        int8_t w[32];
        unpack_seg_i8(blk, seg, w, nullptr);
        for (int i = 0; i < 16; ++i) out[i] = m.dd * (float)w[i] + m.offset;
    }
    static void dequant_row(const uint8_t* blk, int nb, float* out) {
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = blk + b * 210;
            float d = half_to_float(load_u16le(p + 208));
            float dd[16];
            for (int sb = 0; sb < 16; ++sb) dd[sb] = d * (float)load_i8(p + 192 + sb);
            for (int e = 0; e < 256; ++e)
                out[b * 256 + e] = dd[e / 16] * (float)q6k_q(p, e);
        }
    }
};

struct TraitsIQ4_NL {  // f16 d, qs[16] nibbles (low halves first); typ==20
    static constexpr int epb = 32, bpb = 18, seg_len = 32, segs_per_block = 1;
    static SegMeta seg_meta(const uint8_t* blk, int) {
        return SegMeta{half_to_float(load_u16le(blk)), 0.0f};
    }
    static void unpack_seg_i8(const uint8_t* blk, int, int8_t* w, int32_t* wsum) {
        const int8_t* kv = iq4_nl_kvalues();
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            int idx = (i < 16) ? (blk[2 + i] & 0xF) : (blk[2 + i - 16] >> 4);
            int8_t v = kv[idx];
            w[i] = v; s += v;
        }
        if (wsum) *wsum = s;
    }
    static void unpack_seg_f32(const uint8_t* blk, int seg, float* out) {
        SegMeta m = seg_meta(blk, seg);
        int8_t w[32];
        unpack_seg_i8(blk, seg, w, nullptr);
        for (int i = 0; i < 32; ++i) out[i] = m.dd * (float)w[i] + m.offset;
    }
    static void dequant_row(const uint8_t* blk, int nb, float* out) {
        const int8_t* kv = iq4_nl_kvalues();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = blk + b * 18;
            float d = half_to_float(load_u16le(p));
            for (int e = 0; e < 32; ++e) {
                int idx = (e < 16) ? (p[2 + e] & 0xF) : (p[2 + e - 16] >> 4);
                out[b * 32 + e] = d * (float)kv[idx];
            }
        }
    }
};

struct TraitsIQ4_XS {  // f16 d, u16 scales_h, scales_l[4], qs[128]; 8 subblocks; typ==23
    static constexpr int epb = 256, bpb = 136, seg_len = 32, segs_per_block = 8;
    static void sub_scales(const uint8_t* blk, float* dl) {
        float d = half_to_float(load_u16le(blk));
        uint16_t shu = load_u16le(blk + 2);
        for (int sb = 0; sb < 8; ++sb) {
            int sh = (shu >> (2 * sb)) & 0x3;
            int sl = (blk[4 + sb / 2] >> ((sb % 2) * 4)) & 0xF;
            dl[sb] = d * (float)((sl | (sh << 4)) - 32);
        }
    }
    static SegMeta seg_meta(const uint8_t* blk, int seg) {
        float dl[8];
        sub_scales(blk, dl);
        return SegMeta{dl[seg], 0.0f};
    }
    static void unpack_seg_i8(const uint8_t* blk, int seg, int8_t* w, int32_t* wsum) {
        const int8_t* kv = iq4_nl_kvalues();
        int32_t s = 0;
        for (int i = 0; i < 32; ++i) {
            uint8_t byte = blk[8 + seg * 16 + (i % 16)];
            int idx = (i < 16) ? (byte & 0xF) : (byte >> 4);
            int8_t v = kv[idx];
            w[i] = v; s += v;
        }
        if (wsum) *wsum = s;
    }
    static void unpack_seg_f32(const uint8_t* blk, int seg, float* out) {
        SegMeta m = seg_meta(blk, seg);
        int8_t w[32];
        unpack_seg_i8(blk, seg, w, nullptr);
        for (int i = 0; i < 32; ++i) out[i] = m.dd * (float)w[i] + m.offset;
    }
    static void dequant_row(const uint8_t* blk, int nb, float* out) {
        const int8_t* kv = iq4_nl_kvalues();
        for (int b = 0; b < nb; ++b) {
            const uint8_t* p = blk + b * 136;
            float dl[8];
            sub_scales(p, dl);
            for (int e = 0; e < 256; ++e) {
                int sb = e / 32, i = e % 32;
                uint8_t byte = p[8 + sb * 16 + (i % 16)];
                int idx = (i < 16) ? (byte & 0xF) : (byte >> 4);
                out[b * 256 + e] = dl[sb] * (float)kv[idx];
            }
        }
    }
};

// ---- scalar reference dequantization (ground truth) ---------------------------
inline void dequantize_row_f32(const uint8_t* blk, int nb, float* out) {
    std::memcpy(out, blk, (size_t)nb * 4);  // GGUF is little-endian; x86 hosts are too
}
inline void dequantize_row_f16(const uint8_t* blk, int nb, float* out) {
    for (int i = 0; i < nb; ++i) out[i] = half_to_float(load_u16le(blk + 2 * i));
}
inline void dequantize_row_bf16(const uint8_t* blk, int nb, float* out) {
    for (int i = 0; i < nb; ++i) out[i] = bf16_to_float(load_u16le(blk + 2 * i));
}
inline void dequantize_row_q8_0(const uint8_t* blk, int nb, float* out) { TraitsQ8_0::dequant_row(blk, nb, out); }
inline void dequantize_row_q4_k(const uint8_t* blk, int nb, float* out) { TraitsQ4_K::dequant_row(blk, nb, out); }
inline void dequantize_row_q5_k(const uint8_t* blk, int nb, float* out) { TraitsQ5_K::dequant_row(blk, nb, out); }
inline void dequantize_row_q6_k(const uint8_t* blk, int nb, float* out) { TraitsQ6_K::dequant_row(blk, nb, out); }
inline void dequantize_row_iq4_nl(const uint8_t* blk, int nb, float* out) { TraitsIQ4_NL::dequant_row(blk, nb, out); }
inline void dequantize_row_iq4_xs(const uint8_t* blk, int nb, float* out) { TraitsIQ4_XS::dequant_row(blk, nb, out); }

inline void dequantize_row(int type_id, const uint8_t* blk, int nb, float* out) {
    switch (type_id) {
        case QT_F32: dequantize_row_f32(blk, nb, out); break;
        case QT_F16: dequantize_row_f16(blk, nb, out); break;
        case QT_BF16: dequantize_row_bf16(blk, nb, out); break;
        case QT_Q8_0: dequantize_row_q8_0(blk, nb, out); break;
        case QT_Q4_K: dequantize_row_q4_k(blk, nb, out); break;
        case QT_Q5_K: dequantize_row_q5_k(blk, nb, out); break;
        case QT_Q6_K: dequantize_row_q6_k(blk, nb, out); break;
        case QT_IQ4_NL: dequantize_row_iq4_nl(blk, nb, out); break;
        case QT_IQ4_XS: dequantize_row_iq4_xs(blk, nb, out); break;
        default: break;
    }
}

// Scalar reference GEMV: dequantizes one block at a time into a stack buffer
// and dots in float. This is the correctness ground truth for the fast paths.
inline void gemv_ref(int type_id, const uint8_t* Wq, const float* x, float* y,
                     int rows, int cols) {
    int epb = 1, bpb = 4;
    if (!quant_block_info(type_id, epb, bpb)) {
        for (int r = 0; r < rows; ++r) y[r] = 0.0f;
        return;
    }
    const int row_bytes = ((cols + epb - 1) / epb) * bpb;
    const int max_nb = std::max(1, 256 / epb);
    float tmp[256];
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        float acc = 0.0f;
        int c0 = 0;
        while (c0 < cols) {
            int blocks_rem = (cols - c0 + epb - 1) / epb;
            int nb = std::min(blocks_rem, max_nb);
            dequantize_row(type_id, row + (c0 / epb) * bpb, nb, tmp);
            int cmax = std::min(cols, c0 + nb * epb);
            for (int c = c0; c < cmax; ++c) acc += tmp[c - c0] * x[c];
            c0 += nb * epb;
        }
        y[r] = acc;
    }
}

// ---- fast GEMV: exact float path (AVX2 FMA when available) --------------------
template <typename Traits>
inline void gemv_generic_fma(const uint8_t* Wq, const float* x, float* y,
                             int rows, int cols) {
    constexpr int EPB = Traits::epb, BPB = Traits::bpb;
    constexpr int SEG = Traits::seg_len, SPB = Traits::segs_per_block;
    const int row_bytes = ((cols + EPB - 1) / EPB) * BPB;
    const int full_blocks = cols / EPB;
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        float acc = 0.0f;
#if QK_HAS_AVX2
        __m256 accv = _mm256_setzero_ps();
#endif
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * BPB;
            for (int seg = 0; seg < SPB; ++seg) {
                float buf[32];
                Traits::unpack_seg_f32(blk, seg, buf);
                const float* xs = x + b * EPB + seg * SEG;
#if QK_HAS_AVX2
                for (int j = 0; j < SEG; j += 8)
                    accv = fmadd256(_mm256_loadu_ps(buf + j), _mm256_loadu_ps(xs + j), accv);
#else
                for (int j = 0; j < SEG; ++j) acc += buf[j] * xs[j];
#endif
            }
        }
#if QK_HAS_AVX2
        acc = hsum256_ps(accv);
#endif
        if (full_blocks * EPB < cols) {  // partial tail block, exact float dot
            float tmp[256];
            Traits::dequant_row(row + (size_t)full_blocks * BPB, 1, tmp);
            for (int c = full_blocks * EPB; c < cols; ++c)
                acc += tmp[c - full_blocks * EPB] * x[c];
        }
        y[r] = acc;
    }
}

#if QK_HAS_AVX2
template <>
inline void gemv_generic_fma<TraitsIQ4_XS>(const uint8_t* Wq, const float* x, float* y,
                                           int rows, int cols) {
    const int row_bytes = ((cols + 255) / 256) * 136;
    const int full_blocks = cols / 256;
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)iq4_nl_kvalues()));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        __m256 vacc = _mm256_setzero_ps();
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            float d = half_to_float(load_u16le(blk));
            uint16_t sh = load_u16le(blk + 2);
            const uint8_t* sl = blk + 4;
            const uint8_t* qs = blk + 8;
            const float* xb = x + b * 256;
            for (int seg = 0; seg < 8; ++seg) {
                int ls = ((sl[seg >> 1] >> (4 * (seg & 1))) & 0x0F) | (((sh >> (2 * seg)) & 3) << 4);
                __m256 vdd = _mm256_set1_ps(d * (float)(ls - 32));
                __m128i q16 = _mm_loadu_si128((const __m128i*)(qs + seg * 16));
                __m128i lo = _mm_and_si128(q16, mask_0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f);
                __m256i w = _mm256_shuffle_epi8(lut, _mm256_set_m128i(hi, lo));
                __m128i wlo = _mm256_castsi256_si128(w);
                __m128i whi = _mm256_extracti128_si256(w, 1);
                const float* xs = xb + seg * 32;
                __m256 s0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(wlo)), _mm256_loadu_ps(xs));
                __m256 s1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(wlo, 8))), _mm256_loadu_ps(xs + 8));
                __m256 s2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(whi)), _mm256_loadu_ps(xs + 16));
                __m256 s3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(whi, 8))), _mm256_loadu_ps(xs + 24));
                __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
                vacc = _mm256_fmadd_ps(vdd, sum, vacc);
            }
        }
        float acc = hsum256_ps(vacc);
        if (full_blocks * 256 < cols) {
            float tmp[256];
            TraitsIQ4_XS::dequant_row(row + (size_t)full_blocks * 136, 1, tmp);
            for (int c = full_blocks * 256; c < cols; ++c)
                acc += tmp[c - full_blocks * 256] * x[c];
        }
        y[r] = acc;
    }
}

template <>
inline void gemv_generic_fma<TraitsQ5_K>(const uint8_t* Wq, const float* x, float* y,
                                         int rows, int cols) {
    const int row_bytes = ((cols + 255) / 256) * 176;
    const int full_blocks = cols / 256;
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        __m256 vacc = _mm256_setzero_ps();
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            float dd[8], dm[8];
            k_super_scales(blk, dd, dm);
            __m256i qh32 = _mm256_loadu_si256((const __m256i*)(blk + 16));
            const uint8_t* qs = blk + 48;
            const float* xb = x + b * 256;
            for (int seg = 0; seg < 8; ++seg) {
                __m256i q32 = _mm256_loadu_si256((const __m256i*)(qs + (seg >> 1) * 32));
                __m256i q_lo = _mm256_and_si256((seg & 1) ? _mm256_srli_epi16(q32, 4) : q32, mask_0f);
                __m256i bmask = _mm256_set1_epi8((char)(1 << seg));
                __m256i hi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, bmask), bmask), bit16);
                __m256i q = _mm256_or_si256(q_lo, hi);  // 0..31 unsigned
                __m128i qlo = _mm256_castsi256_si128(q);
                __m128i qhi = _mm256_extracti128_si256(q, 1);
                __m256 vdd = _mm256_set1_ps(dd[seg]);
                __m256 vdm = _mm256_set1_ps(-dm[seg]);
                const float* xs = xb + seg * 32;
                auto do8 = [&](__m128i q8, const float* xp) {
                    __m256 xv = _mm256_loadu_ps(xp);
                    __m256 qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q8));
                    __m256 wf = _mm256_fmadd_ps(vdd, qf, vdm);
                    vacc = _mm256_fmadd_ps(wf, xv, vacc);
                };
                do8(qlo, xs);
                do8(_mm_srli_si128(qlo, 8), xs + 8);
                do8(qhi, xs + 16);
                do8(_mm_srli_si128(qhi, 8), xs + 24);
            }
        }
        float acc = hsum256_ps(vacc);
        if (full_blocks * 256 < cols) {
            float tmp[256];
            TraitsQ5_K::dequant_row(row + (size_t)full_blocks * 176, 1, tmp);
            for (int c = full_blocks * 256; c < cols; ++c)
                acc += tmp[c - full_blocks * 256] * x[c];
        }
        y[r] = acc;
    }
}
#endif

// ---- fast GEMV: VNNI int path ---------------------------------------------------
// Activations are quantized to int8 once per call (O(cols), amortized over all
// rows). Per segment (32 elems, 16 for Q6_K): unpack centered int8 weights,
// wsum, dpbusd dot -> exact integer dot vs quantized activations, then
// acc += dd * (dot*sx) + offset * (segsum*sx). Integer dots are accumulated in
// float per segment, so no i32 overflow is possible (max |dot| per 32-segment
// is ~5*10^5). Scratch is thread_local: do not nest gemv calls on one thread.
struct GemvScratch {
    std::vector<int8_t> xq;
    std::vector<uint8_t> xu;
    std::vector<int32_t> segsum;
};
inline GemvScratch& gemv_scratch() {
    thread_local GemvScratch s;
    return s;
}

template <typename Traits>
inline void gemv_generic_int(const uint8_t* Wq, const float* x, float* y,
                             int rows, int cols) {
    constexpr int EPB = Traits::epb, BPB = Traits::bpb;
    constexpr int SEG = Traits::seg_len, SPB = Traits::segs_per_block;
    const int row_bytes = ((cols + EPB - 1) / EPB) * BPB;
    const int full_blocks = cols / EPB;

    GemvScratch& sc = gemv_scratch();
    sc.xq.resize((size_t)std::max(cols, 0));
    sc.xu.resize((size_t)std::max(cols, 0));
    float xmax = 0.0f;
    for (int c = 0; c < cols; ++c) xmax = std::max(xmax, std::abs(x[c]));
    const float sx = (xmax > 0.0f) ? xmax / 127.0f : 1.0f;  // x all zero -> dots are 0 anyway
    for (int c = 0; c < cols; ++c) {
        int q = (int)std::lround(x[c] / sx);
        q = std::max(-127, std::min(127, q));
        sc.xq[(size_t)c] = (int8_t)q;
        sc.xu[(size_t)c] = (uint8_t)(q + 128);
    }
    const int nseg = (cols + SEG - 1) / SEG;
    sc.segsum.resize((size_t)nseg);
    for (int s = 0; s < nseg; ++s) {
        int32_t sum = 0;
        int c1 = std::min(cols, (s + 1) * SEG);
        for (int c = s * SEG; c < c1; ++c) sum += sc.xq[(size_t)c];
        sc.segsum[(size_t)s] = sum;
    }

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        float acc = 0.0f;
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * BPB;
            for (int seg = 0; seg < SPB; ++seg) {
                int8_t w[32] = {};
                int32_t wsum = 0;
                Traits::unpack_seg_i8(blk, seg, w, &wsum);
                SegMeta m = Traits::seg_meta(blk, seg);
                int c0 = b * EPB + seg * SEG;
                int32_t dot = dot_u8_s8(sc.xu.data() + c0, w, SEG, wsum);
                acc += m.dd * ((float)dot * sx);
                if (m.offset != 0.0f)
                    acc += m.offset * ((float)sc.segsum[(size_t)(c0 / SEG)] * sx);
            }
        }
        if (full_blocks * EPB < cols) {
            float tmp[256];
            Traits::dequant_row(row + (size_t)full_blocks * BPB, 1, tmp);
            for (int c = full_blocks * EPB; c < cols; ++c)
                acc += tmp[c - full_blocks * EPB] * x[c];
        }
        y[r] = acc;
    }
}

#if QK_HAS_VNNI256
inline float quantize_x_vnni(const float* x, int cols, GemvScratch& sc) {
    sc.xq.resize((size_t)std::max(cols, 0));
    sc.xu.resize((size_t)std::max(cols, 0));
    __m256 vmax = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_loadu_ps(x + c), abs_mask));
    }
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float xmax = _mm_cvtss_f32(m128);
    for (; c < cols; ++c) xmax = std::max(xmax, std::abs(x[c]));

    const float sx = (xmax > 0.0f) ? xmax / 127.0f : 1.0f;
    const float inv_sx = 1.0f / sx;
    const __m256 vinv = _mm256_set1_ps(inv_sx);
    const __m256i vmin = _mm256_set1_epi32(-127);
    const __m256i vmax_i = _mm256_set1_epi32(127);
    const __m256i v128 = _mm256_set1_epi32(128);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);
    const int nseg = (cols + 31) / 32;
    sc.segsum.resize((size_t)nseg);

    c = 0;
    for (; c + 32 <= cols; c += 32) {
        __m256i q0 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c), vinv))));
        __m256i q1 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 8), vinv))));
        __m256i q2 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 16), vinv))));
        __m256i q3 = _mm256_min_epi32(vmax_i, _mm256_max_epi32(vmin, _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + c + 24), vinv))));
        __m256i p01 = _mm256_packs_epi32(q0, q1);
        __m256i p23 = _mm256_packs_epi32(q2, q3);
        __m256i p = _mm256_packs_epi16(p01, p23);
        // Fix lane ordering from packs: [0..3,8..11,16..19,24..27 | 4..7,...]
        // Simpler: just store q0..q3? No, permutevar8x32 on epi32 or packs:
        // Actually, packs_epi32+packs_epi16 interleave 128-bit lanes:
        // p01 has [q0[0..3], q1[0..3] | q0[4..7], q1[4..7]]
        // p has [q0[0..3], q1[0..3], q2[0..3], q3[0..3] | q0[4..7], q1[4..7], q2[4..7], q3[4..7]]
        // Permute 32-bit dwords [0, 4, 1, 5, 2, 6, 3, 7]:
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        __m256i xq_v = _mm256_permutevar8x32_epi32(p, perm);
        __m256i xu_v = _mm256_add_epi8(xq_v, _mm256_set1_epi8((char)128));
        _mm256_storeu_si256((__m256i*)(sc.xq.data() + c), xq_v);
        _mm256_storeu_si256((__m256i*)(sc.xu.data() + c), xu_v);
        __m256i ss = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, xq_v), ones_i16);
        sc.segsum[(size_t)(c / 32)] = hsum256_epi32(ss);
    }
    (void)v128;
    for (; c < cols; ++c) {
        int q = (int)std::lround(x[c] * inv_sx);
        q = std::max(-127, std::min(127, q));
        sc.xq[(size_t)c] = (int8_t)q;
        sc.xu[(size_t)c] = (uint8_t)(q + 128);
    }
    if (c < nseg * 32 && (cols % 32) != 0) {
        int32_t sum = 0;
        for (int i = (cols / 32) * 32; i < cols; ++i) sum += sc.xq[(size_t)i];
        sc.segsum[(size_t)(cols / 32)] = sum;
    }
    return sx;
}

template <>
inline void gemv_generic_int<TraitsQ8_0>(const uint8_t* Wq, const float* x, float* y,
                                         int rows, int cols) {
    const int row_bytes = ((cols + 31) / 32) * 34;
    const int full_blocks = cols / 32;
    GemvScratch& sc = gemv_scratch();
    const float sx = quantize_x_vnni(x, cols, sc);
    const uint8_t* xu = sc.xu.data();
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
        const uint8_t* r0 = Wq + (size_t)r * row_bytes;
        const uint8_t* r1 = r0 + row_bytes;
        const uint8_t* r2 = r1 + row_bytes;
        const uint8_t* r3 = r2 + row_bytes;
        __m256 v0 = _mm256_setzero_ps(), v1 = _mm256_setzero_ps();
        __m256 v2 = _mm256_setzero_ps(), v3 = _mm256_setzero_ps();
        const __m256 vsx = _mm256_set1_ps(sx);
        for (int b = 0; b < full_blocks; ++b) {
            const size_t off = (size_t)b * 34;
            __m256i xv = _mm256_loadu_si256((const __m256i*)(xu + b * 32));
            auto do_blk = [&](const uint8_t* blk, __m256& vacc) {
                __m256 vd = _mm256_set1_ps(half_to_float(load_u16le(blk)));
                __m256i w = _mm256_loadu_si256((const __m256i*)(blk + 2));
                __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, w);
                __m256i ws = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w), ones_i16);
                __m256i diff = _mm256_sub_epi32(dv, _mm256_slli_epi32(ws, 7));
                vacc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(diff), vacc);
            };
            do_blk(r0 + off, v0);
            do_blk(r1 + off, v1);
            do_blk(r2 + off, v2);
            do_blk(r3 + off, v3);
        }
        float a0 = hsum256_ps(_mm256_mul_ps(v0, vsx));
        float a1 = hsum256_ps(_mm256_mul_ps(v1, vsx));
        float a2 = hsum256_ps(_mm256_mul_ps(v2, vsx));
        float a3 = hsum256_ps(_mm256_mul_ps(v3, vsx));
        if (full_blocks * 32 < cols) {
            float tmp[32];
            const size_t tail = (size_t)full_blocks * 34;
            auto do_tail = [&](const uint8_t* blk, float& acc) {
                TraitsQ8_0::dequant_row(blk, 1, tmp);
                for (int c = full_blocks * 32; c < cols; ++c) acc += tmp[c - full_blocks * 32] * x[c];
            };
            do_tail(r0 + tail, a0); do_tail(r1 + tail, a1);
            do_tail(r2 + tail, a2); do_tail(r3 + tail, a3);
        }
        y[r] = a0; y[r + 1] = a1; y[r + 2] = a2; y[r + 3] = a3;
    }
    for (; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        __m256 vacc = _mm256_setzero_ps();
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 34;
            __m256 vd = _mm256_set1_ps(half_to_float(load_u16le(blk)));
            __m256i w = _mm256_loadu_si256((const __m256i*)(blk + 2));
            __m256i xv = _mm256_loadu_si256((const __m256i*)(xu + b * 32));
            __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, w);
            __m256i ws = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w), ones_i16);
            __m256i diff = _mm256_sub_epi32(dv, _mm256_slli_epi32(ws, 7));
            vacc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(diff), vacc);
        }
        float acc = hsum256_ps(vacc) * sx;
        if (full_blocks * 32 < cols) {
            float tmp[32];
            TraitsQ8_0::dequant_row(row + (size_t)full_blocks * 34, 1, tmp);
            for (int c = full_blocks * 32; c < cols; ++c)
                acc += tmp[c - full_blocks * 32] * x[c];
        }
        y[r] = acc;
    }
}

template <>
inline void gemv_generic_int<TraitsIQ4_XS>(const uint8_t* Wq, const float* x, float* y,
                                           int rows, int cols) {
    const int row_bytes = ((cols + 255) / 256) * 136;
    const int full_blocks = cols / 256;
    GemvScratch& sc = gemv_scratch();
    const float sx = quantize_x_vnni(x, cols, sc);
    const uint8_t* xu = sc.xu.data();
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_loadu_si128((const __m128i*)iq4_nl_kvalues()));
    const __m128i mask_0f = _mm_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        __m256 vacc = _mm256_setzero_ps();
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 136;
            float d = half_to_float(load_u16le(blk));
            uint16_t sh = load_u16le(blk + 2);
            const uint8_t* sl = blk + 4;
            const uint8_t* qs = blk + 8;
            const uint8_t* xb = xu + b * 256;
            for (int seg = 0; seg < 8; ++seg) {
                int ls = ((sl[seg >> 1] >> (4 * (seg & 1))) & 0x0F) | (((sh >> (2 * seg)) & 3) << 4);
                __m256 vdd = _mm256_set1_ps(d * (float)(ls - 32));
                __m128i q16 = _mm_loadu_si128((const __m128i*)(qs + seg * 16));
                __m128i lo = _mm_and_si128(q16, mask_0f);
                __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_0f);
                __m256i idx = _mm256_set_m128i(hi, lo);
                __m256i w = _mm256_shuffle_epi8(lut, idx);
                __m256i xv = _mm256_loadu_si256((const __m256i*)(xb + seg * 32));
                __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, w);
                __m256i ws = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w), ones_i16);
                __m256i diff = _mm256_sub_epi32(dv, _mm256_slli_epi32(ws, 7));
                vacc = _mm256_fmadd_ps(vdd, _mm256_cvtepi32_ps(diff), vacc);
            }
        }
        float acc = hsum256_ps(vacc) * sx;
        if (full_blocks * 256 < cols) {
            float tmp[256];
            TraitsIQ4_XS::dequant_row(row + (size_t)full_blocks * 136, 1, tmp);
            for (int c = full_blocks * 256; c < cols; ++c)
                acc += tmp[c - full_blocks * 256] * x[c];
        }
        y[r] = acc;
    }
}

template <>
inline void gemv_generic_int<TraitsQ4_K>(const uint8_t* Wq, const float* x, float* y,
                                         int rows, int cols) {
    const int row_bytes = ((cols + 255) / 256) * 144;
    const int full_blocks = cols / 256;
    GemvScratch& sc = gemv_scratch();
    const float sx = quantize_x_vnni(x, cols, sc);
    const uint8_t* xu = sc.xu.data();
    const int32_t* segsum = sc.segsum.data();
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i eight = _mm256_set1_epi8(8);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        __m256 vacc = _mm256_setzero_ps();
        float acc_off = 0.0f;
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 144;
            float dd[8], dm[8];
            k_super_scales(blk, dd, dm);
            const uint8_t* qs = blk + 16;
            const uint8_t* xb = xu + b * 256;
            for (int seg = 0; seg < 8; ++seg) {
                __m256i q32 = _mm256_loadu_si256((const __m256i*)(qs + (seg >> 1) * 32));
                __m256i q = _mm256_and_si256((seg & 1) ? _mm256_srli_epi16(q32, 4) : q32, mask_0f);
                __m256i w = _mm256_sub_epi8(q, eight);
                __m256i xv = _mm256_loadu_si256((const __m256i*)(xb + seg * 32));
                __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, w);
                __m256i ws = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w), ones_i16);
                __m256i diff = _mm256_sub_epi32(dv, _mm256_slli_epi32(ws, 7));
                vacc = _mm256_fmadd_ps(_mm256_set1_ps(dd[seg]), _mm256_cvtepi32_ps(diff), vacc);
                float off = 8.0f * dd[seg] - dm[seg];
                acc_off += off * (float)segsum[b * 8 + seg];
            }
        }
        float acc = (hsum256_ps(vacc) + acc_off) * sx;
        if (full_blocks * 256 < cols) {
            float tmp[256];
            TraitsQ4_K::dequant_row(row + (size_t)full_blocks * 144, 1, tmp);
            for (int c = full_blocks * 256; c < cols; ++c)
                acc += tmp[c - full_blocks * 256] * x[c];
        }
        y[r] = acc;
    }
}

template <>
inline void gemv_generic_int<TraitsQ5_K>(const uint8_t* Wq, const float* x, float* y,
                                         int rows, int cols) {
    const int row_bytes = ((cols + 255) / 256) * 176;
    const int full_blocks = cols / 256;
    GemvScratch& sc = gemv_scratch();
    const float sx = quantize_x_vnni(x, cols, sc);
    const uint8_t* xu = sc.xu.data();
    const int32_t* segsum = sc.segsum.data();
    const __m256i mask_0f = _mm256_set1_epi8(0x0F);
    const __m256i bit16 = _mm256_set1_epi8(0x10);
    const __m256i sixteen = _mm256_set1_epi8(16);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * row_bytes;
        __m256 vacc = _mm256_setzero_ps();
        float acc_off = 0.0f;
        for (int b = 0; b < full_blocks; ++b) {
            const uint8_t* blk = row + (size_t)b * 176;
            float dd[8], dm[8];
            k_super_scales(blk, dd, dm);
            __m256i qh32 = _mm256_loadu_si256((const __m256i*)(blk + 16));
            const uint8_t* qs = blk + 48;
            const uint8_t* xb = xu + b * 256;
            for (int seg = 0; seg < 8; ++seg) {
                __m256i q32 = _mm256_loadu_si256((const __m256i*)(qs + (seg >> 1) * 32));
                __m256i q_lo = _mm256_and_si256((seg & 1) ? _mm256_srli_epi16(q32, 4) : q32, mask_0f);
                __m256i bmask = _mm256_set1_epi8((char)(1 << seg));
                __m256i hi = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh32, bmask), bmask), bit16);
                __m256i w = _mm256_sub_epi8(_mm256_or_si256(q_lo, hi), sixteen);
                __m256i xv = _mm256_loadu_si256((const __m256i*)(xb + seg * 32));
                __m256i dv = _mm256_dpbusd_epi32(_mm256_setzero_si256(), xv, w);
                __m256i ws = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_u8, w), ones_i16);
                __m256i diff = _mm256_sub_epi32(dv, _mm256_slli_epi32(ws, 7));
                vacc = _mm256_fmadd_ps(_mm256_set1_ps(dd[seg]), _mm256_cvtepi32_ps(diff), vacc);
                float off = 16.0f * dd[seg] - dm[seg];
                acc_off += off * (float)segsum[b * 8 + seg];
            }
        }
        float acc = (hsum256_ps(vacc) + acc_off) * sx;
        if (full_blocks * 256 < cols) {
            float tmp[256];
            TraitsQ5_K::dequant_row(row + (size_t)full_blocks * 176, 1, tmp);
            for (int c = full_blocks * 256; c < cols; ++c)
                acc += tmp[c - full_blocks * 256] * x[c];
        }
        y[r] = acc;
    }
}
#endif  // QK_HAS_VNNI256

template <typename Traits>
inline void gemv_quant(const uint8_t* Wq, const float* x, float* y, int rows, int cols) {
    if (use_vnni256() || use_vnni512())
        gemv_generic_int<Traits>(Wq, x, y, rows, cols);
    else
        gemv_generic_fma<Traits>(Wq, x, y, rows, cols);
}

// ---- F32 / F16 / BF16 GEMV (exact float paths) ----------------------------------
inline void gemv_f32(const uint8_t* Wq, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const float* row = (const float*)(Wq + (size_t)r * cols * 4);
        float acc = 0.0f;
        int c = 0;
#if QK_HAS_AVX2
        __m256 accv = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8)
            accv = fmadd256(_mm256_loadu_ps(row + c), _mm256_loadu_ps(x + c), accv);
        acc = hsum256_ps(accv);
#endif
        for (; c < cols; ++c) acc += row[c] * x[c];
        y[r] = acc;
    }
}

inline void gemv_f16(const uint8_t* Wq, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * cols * 2;
        float acc = 0.0f;
        int c = 0;
#if QK_HAS_AVX2
        __m256 accv = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8) {
#if QK_HAS_F16C
            __m128i hv = _mm_loadu_si128((const __m128i*)(row + 2 * c));
            accv = fmadd256(_mm256_cvtph_ps(hv), _mm256_loadu_ps(x + c), accv);
#else
            float buf[8];
            for (int j = 0; j < 8; ++j) buf[j] = half_to_float(load_u16le(row + 2 * (c + j)));
            accv = fmadd256(_mm256_loadu_ps(buf), _mm256_loadu_ps(x + c), accv);
#endif
        }
        acc = hsum256_ps(accv);
#endif
        for (; c < cols; ++c) acc += half_to_float(load_u16le(row + 2 * c)) * x[c];
        y[r] = acc;
    }
}

inline void gemv_bf16(const uint8_t* Wq, const float* x, float* y, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        const uint8_t* row = Wq + (size_t)r * cols * 2;
        float acc = 0.0f;
        int c = 0;
#if QK_HAS_AVX2
        __m256 accv = _mm256_setzero_ps();
        for (; c + 8 <= cols; c += 8) {
            __m128i hv = _mm_loadu_si128((const __m128i*)(row + 2 * c));
            __m256i wv = _mm256_slli_epi32(_mm256_cvtepu16_epi32(hv), 16);
            accv = fmadd256(_mm256_castsi256_ps(wv), _mm256_loadu_ps(x + c), accv);
        }
        acc = hsum256_ps(accv);
#endif
        for (; c < cols; ++c) acc += bf16_to_float(load_u16le(row + 2 * c)) * x[c];
        y[r] = acc;
    }
}

// ---- public per-type GEMV entry points -------------------------------------------
inline void gemv_q8_0(const uint8_t* Wq, const float* x, float* y, int rows, int cols) { gemv_quant<TraitsQ8_0>(Wq, x, y, rows, cols); }
inline void gemv_q4_k(const uint8_t* Wq, const float* x, float* y, int rows, int cols) { gemv_quant<TraitsQ4_K>(Wq, x, y, rows, cols); }
inline void gemv_q5_k(const uint8_t* Wq, const float* x, float* y, int rows, int cols) { gemv_quant<TraitsQ5_K>(Wq, x, y, rows, cols); }
inline void gemv_q6_k(const uint8_t* Wq, const float* x, float* y, int rows, int cols) { gemv_quant<TraitsQ6_K>(Wq, x, y, rows, cols); }
inline void gemv_iq4_nl(const uint8_t* Wq, const float* x, float* y, int rows, int cols) { gemv_quant<TraitsIQ4_NL>(Wq, x, y, rows, cols); }
inline void gemv_iq4_xs(const uint8_t* Wq, const float* x, float* y, int rows, int cols) { gemv_quant<TraitsIQ4_XS>(Wq, x, y, rows, cols); }

inline void gemv(int type_id, const uint8_t* Wq, const float* x, float* y, int rows, int cols) {
    switch (type_id) {
        case QT_F32: gemv_f32(Wq, x, y, rows, cols); break;
        case QT_F16: gemv_f16(Wq, x, y, rows, cols); break;
        case QT_BF16: gemv_bf16(Wq, x, y, rows, cols); break;
        case QT_Q8_0: gemv_q8_0(Wq, x, y, rows, cols); break;
        case QT_Q4_K: gemv_q4_k(Wq, x, y, rows, cols); break;
        case QT_Q5_K: gemv_q5_k(Wq, x, y, rows, cols); break;
        case QT_Q6_K: gemv_q6_k(Wq, x, y, rows, cols); break;
        case QT_IQ4_NL: gemv_iq4_nl(Wq, x, y, rows, cols); break;
        case QT_IQ4_XS: gemv_iq4_xs(Wq, x, y, rows, cols); break;
        default:
            for (int r = 0; r < rows; ++r) y[r] = 0.0f;
            break;
    }
}

}  // namespace qk
