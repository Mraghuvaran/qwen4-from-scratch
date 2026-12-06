// gemv_bench.cpp -- self-test + one-tensor GEMV benchmark for quant_kernels.hpp.
//
//   gemv_bench --selftest
//   gemv_bench --list <gguf_path>
//   gemv_bench <gguf_path> <tensor_name> [rows]
//
// Bench mode reads only the requested tensor's first `rows` GEMV rows from the
// shard (never the whole model), times scalar-reference GEMV vs the fast GEMV,
// verifies against the reference, and prints stored GB/s and Gw/s.
// The bench activation vector is int8-grid-aligned (forced max |x| = 127/256),
// so the VNNI path (which int8-quantizes activations) is compared exactly; see
// README.md "Numerical tolerance" for the production-engine error bound.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "gguf_min.hpp"
#include "quant_kernels.hpp"

namespace {

void put_u16le(std::vector<uint8_t>& buf, size_t off, uint16_t v) {
    buf[off] = (uint8_t)(v & 0xFFu);
    buf[off + 1] = (uint8_t)((v >> 8) & 0xFFu);
}

struct ErrStats {
    double max_abs = 0.0;
    double scaled = 0.0;  // max_abs / max(1, max|y_ref|)
    bool finite = true;
};

ErrStats err_stats(const std::vector<float>& yref, const std::vector<float>& yfast) {
    ErrStats s;
    double mxr = 0.0;
    for (size_t i = 0; i < yref.size(); ++i) {
        if (!std::isfinite(yref[i]) || !std::isfinite(yfast[i])) s.finite = false;
        mxr = std::max(mxr, (double)std::abs(yref[i]));
        s.max_abs = std::max(s.max_abs, (double)std::abs((double)yref[i] - (double)yfast[i]));
    }
    s.scaled = s.max_abs / std::max(1.0, mxr);
    return s;
}

// Activation vector on an exact int8 grid: x = q/256 with q in [-127,127] and
// |x| pinned to 127/256 at both ends, so per-GEMV int8 activation quantization
// (sx = max|x|/127 = 1/256) recovers q exactly. Isolates kernel bugs from
// activation-quantization error in tests/bench.
std::vector<float> make_grid_x(int cols, std::mt19937& rng) {
    std::uniform_int_distribution<int> d(-127, 127);
    std::vector<float> x((size_t)cols);
    for (int c = 0; c < cols; ++c) x[(size_t)c] = (float)d(rng) / 256.0f;
    if (cols > 0) x[0] = 127.0f / 256.0f;
    if (cols > 1) x[1] = -127.0f / 256.0f;
    return x;
}

// Random raw blocks for `rows` x `cols`, with float-scale fields patched to
// finite halves (random f16 bits would often be inf/NaN and poison the dot).
std::vector<uint8_t> make_random_weights(int type_id, int rows, int cols, std::mt19937& rng) {
    int epb = 1, bpb = 4;
    qk::quant_block_info(type_id, epb, bpb);
    const int row_bytes = ((cols + epb - 1) / epb) * bpb;
    std::vector<uint8_t> w((size_t)rows * row_bytes);
    if (type_id == qk::QT_F32) {
        std::uniform_real_distribution<float> d(-0.05f, 0.05f);
        for (int i = 0; i < rows * cols; ++i) {
            float v = d(rng);
            std::memcpy(&w[(size_t)i * 4], &v, 4);
        }
        return w;
    }
    if (type_id == qk::QT_F16 || type_id == qk::QT_BF16) {
        std::uniform_real_distribution<float> d(-0.05f, 0.05f);
        for (int i = 0; i < rows * cols; ++i) {
            float v = d(rng);
            uint16_t bits;
            if (type_id == qk::QT_F16) {
                bits = qk::float_to_half(v);
            } else {
                uint32_t u;
                std::memcpy(&u, &v, 4);
                bits = (uint16_t)(u >> 16);
            }
            put_u16le(w, (size_t)i * 2, bits);
        }
        return w;
    }
    std::uniform_int_distribution<int> d(0, 255);
    for (uint8_t& byte : w) byte = (uint8_t)d(rng);
    const int nblocks_row = (cols + epb - 1) / epb;
    auto patch = [&](size_t off) { put_u16le(w, off, qk::float_to_half(0.013f)); };
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblocks_row; ++b) {
            size_t base = (size_t)r * row_bytes + (size_t)b * bpb;
            switch (type_id) {
                case qk::QT_Q8_0: patch(base + 0); break;
                case qk::QT_Q4_K: patch(base + 0); patch(base + 2); break;
                case qk::QT_Q5_K: patch(base + 0); patch(base + 2); break;
                case qk::QT_Q6_K: patch(base + 208); break;
                case qk::QT_IQ4_NL: patch(base + 0); break;
                case qk::QT_IQ4_XS: patch(base + 0); break;
                default: break;
            }
        }
    }
    return w;
}

bool test_one_type(int type_id, const char* name) {
    int epb = 1, bpb = 4;
    qk::quant_block_info(type_id, epb, bpb);
    const int cols_full = (epb == 1) ? 192 : epb * 3;
    const int cols_tail = (epb == 1) ? 37 : epb * 2 + 5;  // exercises the partial-block tail
    const std::pair<int, int> cases[2] = {{13, cols_full}, {5, cols_tail}};
    bool all_ok = true;
    double worst_scaled = 0.0;
    for (const auto& cs : cases) {
        const int rows = cs.first, cols = cs.second;
        std::mt19937 rng(1234u + (unsigned)type_id * 7919u + (unsigned)cols);
        std::vector<uint8_t> w = make_random_weights(type_id, rows, cols, rng);
        std::vector<float> x = make_grid_x(cols, rng);
        std::vector<float> yref((size_t)rows), yfast((size_t)rows);
        qk::gemv_ref(type_id, w.data(), x.data(), yref.data(), rows, cols);
        qk::gemv(type_id, w.data(), x.data(), yfast.data(), rows, cols);
        ErrStats s = err_stats(yref, yfast);
        worst_scaled = std::max(worst_scaled, s.scaled);
        bool ok = s.finite && s.scaled <= 1e-3;
        all_ok = all_ok && ok;
        std::printf("  [%s] %s rows=%d cols=%d max_abs=%.3e scaled=%.3e\n",
                    ok ? "PASS" : "FAIL", name, rows, cols, s.max_abs, s.scaled);
    }
    std::printf("[%s] %-7s worst_scaled=%.3e (tol 1e-3)\n", all_ok ? "PASS" : "FAIL", name, worst_scaled);
    return all_ok;
}

// Q8_0 is the one type with a trivially safe in-test quantizer: per-block
// d = max|w|/127 stored as f16, q = round(w / d_stored) clamped to [-127,127].
// Round-trip error must stay within one stored step.
bool test_q8_quantizer() {
    const int rows = 4, cols = 96, epb = 32;
    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> orig((size_t)rows * cols);
    for (float& v : orig) v = d(rng);
    std::vector<uint8_t> w((size_t)rows * (cols / epb) * 34, 0);
    std::vector<float> dstore_of_block((size_t)rows * (cols / epb), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < cols / epb; ++b) {
            float mx = 0.0f;
            for (int i = 0; i < epb; ++i) mx = std::max(mx, std::abs(orig[(size_t)r * cols + b * epb + i]));
            uint16_t bits = qk::float_to_half(mx / 127.0f);
            float ds = qk::half_to_float(bits);
            dstore_of_block[(size_t)r * (cols / epb) + b] = ds;
            size_t base = ((size_t)r * (cols / epb) + b) * 34;
            put_u16le(w, base, bits);
            for (int i = 0; i < epb; ++i) {
                int q = 0;
                if (ds > 0.0f) {
                    q = (int)std::lround(orig[(size_t)r * cols + b * epb + i] / ds);
                    q = std::max(-127, std::min(127, q));
                }
                int8_t v = (int8_t)q;
                std::memcpy(&w[base + 2 + i], &v, 1);
            }
        }
    }
    double worst_ratio = 0.0;
    std::vector<float> deq((size_t)cols);
    for (int r = 0; r < rows; ++r) {
        qk::dequantize_row_q8_0(w.data() + (size_t)r * (cols / epb) * 34, cols / epb, deq.data());
        for (int c = 0; c < cols; ++c) {
            float ds = dstore_of_block[(size_t)r * (cols / epb) + c / epb];
            if (ds > 0.0f) {
                double ratio = (double)std::abs(deq[(size_t)c] - orig[(size_t)r * cols + c]) / ds;
                worst_ratio = std::max(worst_ratio, ratio);
            }
        }
    }
    bool ok = worst_ratio <= 1.0 + 1e-4;
    std::printf("[%s] Q8_0 quantizer round-trip worst_err/step=%.3f (tol 1.0)\n",
                ok ? "PASS" : "FAIL", worst_ratio);
    return ok;
}

struct ByteWriter {
    std::vector<uint8_t> b;
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((uint8_t)(v >> (8 * i))); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((uint8_t)(v >> (8 * i))); }
    void str(const char* s) {
        u64(std::strlen(s));
        for (const char* p = s; *p; ++p) b.push_back((uint8_t)*p);
    }
};

bool test_gguf_parser() {
    ByteWriter w;
    w.u32(0x46554747u);  // 'GGUF'
    w.u32(2);            // version
    w.u64(1);            // tensor_count
    w.u64(3);            // kv_count
    w.str("general.alignment"); w.u32(4); w.u32(32);          // u32 value
    w.str("general.name"); w.u32(8); w.str("synthetic");      // string value
    w.str("some.array"); w.u32(9); w.u32(4); w.u64(3);        // array<u32>[3]
    w.u32(1); w.u32(2); w.u32(3);
    w.str("blk.0.ffn_down.weight");
    w.u32(2); w.u64(4); w.u64(3);  // ggml dims innermost-first
    w.u32(12);                     // Q4_K
    w.u64(16);                     // offset
    gguf::Header h;
    std::string err;
    bool ok = gguf::parse_header(w.b.data(), w.b.size(), h, err);
    if (ok) {
        const gguf::TensorInfo* t = gguf::find_tensor(h, "blk.0.ffn_down.weight");
        ok = t != nullptr && h.alignment == 32 && h.data_start % 32 == 0 &&
             t->shape.size() == 2 && t->shape[0] == 3 && t->shape[1] == 4 &&
             t->type == 12 && gguf::tensor_file_offset(h, *t) == h.data_start + 16 &&
             t->gemv_rows() == 3 && t->gemv_cols() == 4;
    }
    // Corrupt magic must be rejected.
    std::vector<uint8_t> bad = w.b;
    bad[0] = 0x00;
    gguf::Header h2;
    std::string err2;
    bool bad_ok = !gguf::parse_header(bad.data(), bad.size(), h2, err2);
    bool pass = ok && bad_ok;
    std::printf("[%s] gguf_min synthetic header (shape/data_start/offset + bad-magic reject)\n",
                pass ? "PASS" : "FAIL");
    return pass;
}

int run_selftest() {
    const qk::CpuFeatures& cf = qk::cpu_features();
    std::printf("fast path for quantized types: %s\n", qk::fast_path_name(qk::quant_fast_path()));
    std::printf("cpu: avx2=%d avx_vnni=%d avx512f=%d avx512_vnni=%d fma=%d f16c=%d\n",
                cf.avx2 ? 1 : 0, cf.avx_vnni ? 1 : 0, cf.avx512f ? 1 : 0,
                cf.avx512_vnni ? 1 : 0, cf.fma ? 1 : 0, cf.f16c ? 1 : 0);
    struct Named { int id; const char* name; };
    const Named types[] = {
        {qk::QT_F32, "F32"}, {qk::QT_F16, "F16"}, {qk::QT_BF16, "BF16"},
        {qk::QT_Q8_0, "Q8_0"}, {qk::QT_Q4_K, "Q4_K"}, {qk::QT_Q5_K, "Q5_K"},
        {qk::QT_Q6_K, "Q6_K"}, {qk::QT_IQ4_NL, "IQ4_NL"}, {qk::QT_IQ4_XS, "IQ4_XS"},
    };
    bool all = true;
    for (const Named& t : types) all = test_one_type(t.id, t.name) && all;
    all = test_q8_quantizer() && all;
    all = test_gguf_parser() && all;
    std::printf("SELFTEST %s\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}

template <typename F>
double time_ms(F&& fn) {
    fn();
    fn();  // warm-up (includes thread_local scratch growth on the int path)
    auto t0 = std::chrono::steady_clock::now();
    int reps = 0;
    double elapsed = 0.0;
    do {
        fn();
        ++reps;
        elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } while (elapsed < 250.0 && reps < 200);
    return elapsed / reps;
}

int run_list(const char* path) {
    gguf::Header h;
    std::string err;
    if (!gguf::read_header_file(path, h, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    std::printf("file=%s version=%u tensors=%llu kv=%llu alignment=%llu data_start=%llu\n",
                path, h.version, (unsigned long long)h.tensor_count,
                (unsigned long long)h.kv_count, (unsigned long long)h.alignment,
                (unsigned long long)h.data_start);
    for (const gguf::TensorInfo& t : h.tensors) {
        std::printf("  %-48s [", t.name.c_str());
        for (size_t i = 0; i < t.shape.size(); ++i)
            std::printf("%s%llu", i ? "x" : "", (unsigned long long)t.shape[i]);
        std::printf("] %s offset=%llu\n", gguf::type_name(t.type), (unsigned long long)t.offset);
    }
    return 0;
}

int run_bench(const char* path, const char* tensor_name, long long rows_arg) {
    gguf::Header h;
    std::string err;
    if (!gguf::read_header_file(path, h, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    const gguf::TensorInfo* t = gguf::find_tensor(h, tensor_name);
    if (!t) {
        std::fprintf(stderr, "error: tensor '%s' not found. First tensors:\n", tensor_name);
        int shown = 0;
        for (const gguf::TensorInfo& x : h.tensors) {
            if (shown++ >= 20) break;
            std::fprintf(stderr, "  %s\n", x.name.c_str());
        }
        return 2;
    }
    int epb = 1, bpb = 4;
    if (!qk::quant_block_info((int)t->type, epb, bpb)) {
        std::fprintf(stderr, "error: tensor type %s (%u) not implemented by quant_kernels.hpp\n",
                     gguf::type_name(t->type), t->type);
        return 3;
    }
    const uint64_t cols64 = t->gemv_cols();
    const uint64_t rows_total = t->gemv_rows();
    if (cols64 == 0 || rows_total == 0 || cols64 > 0x7FFFFFFFu || rows_total > 0x7FFFFFFFu) {
        std::fprintf(stderr, "error: implausible tensor shape for GEMV bench\n");
        return 3;
    }
    const int cols = (int)cols64;
    uint64_t rows_used = rows_total;
    if (rows_arg > 0) {
        rows_used = std::min(rows_total, (uint64_t)rows_arg);
    } else {
        rows_used = std::min(rows_total, (uint64_t)1024);  // default cap; pass rows to override
    }
    const int row_bytes = ((cols + epb - 1) / epb) * bpb;
    const uint64_t total_bytes = rows_used * (uint64_t)row_bytes;

    std::vector<uint8_t> w((size_t)total_bytes);
    {
        std::ifstream f(path, std::ios::binary);
        if (!f) { std::fprintf(stderr, "error: cannot reopen %s\n", path); return 2; }
        f.seekg((std::streamoff)(h.data_start + t->offset), std::ios::beg);
        f.read(reinterpret_cast<char*>(w.data()), (std::streamsize)w.size());
        if ((uint64_t)f.gcount() != total_bytes) {
            std::fprintf(stderr, "error: short read (%lld of %llu bytes)\n",
                         (long long)f.gcount(), (unsigned long long)total_bytes);
            return 2;
        }
    }

    std::mt19937 rng(12345u);
    std::vector<float> x = make_grid_x(cols, rng);
    const int rows = (int)rows_used;
    std::vector<float> yref((size_t)rows), yfast((size_t)rows);
    qk::gemv_ref((int)t->type, w.data(), x.data(), yref.data(), rows, cols);
    qk::gemv((int)t->type, w.data(), x.data(), yfast.data(), rows, cols);
    ErrStats s = err_stats(yref, yfast);
    bool pass = s.finite && s.scaled <= 1e-3;

    double ms_ref = time_ms([&] { qk::gemv_ref((int)t->type, w.data(), x.data(), yref.data(), rows, cols); });
    double ms_fast = time_ms([&] { qk::gemv((int)t->type, w.data(), x.data(), yfast.data(), rows, cols); });

    const char* path_name = (t->type == qk::QT_F32 || t->type == qk::QT_F16 || t->type == qk::QT_BF16)
                                ? "avx2-fma-exact"
                                : qk::fast_path_name(qk::quant_fast_path());
    auto rate = [&](double ms) {
        double sec = ms / 1000.0;
        double gbs = (double)total_bytes / sec / 1e9;
        double gws = (double)rows * (double)cols / sec / 1e9;
        std::printf("  %6.3f ms  %8.2f stored-GB/s  %8.2f Gw/s\n", ms, gbs, gws);
    };
    std::printf("tensor=%s type=%s shape=[", t->name.c_str(), gguf::type_name(t->type));
    for (size_t i = 0; i < t->shape.size(); ++i)
        std::printf("%s%llu", i ? "x" : "", (unsigned long long)t->shape[i]);
    std::printf("] rows_used=%d cols=%d bytes=%llu fast_path=%s\n", rows, cols,
                (unsigned long long)total_bytes, path_name);
    std::printf("scalar-ref:");
    rate(ms_ref);
    std::printf("fast      :");
    rate(ms_fast);
    std::printf("verify max_abs=%.3e scaled_rel=%.3e %s (tol 1e-3, grid-aligned x)\n",
                s.max_abs, s.scaled, pass ? "PASS" : "FAIL");
    return pass ? 0 : 4;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--selftest") == 0) return run_selftest();
    if (argc >= 3 && std::strcmp(argv[1], "--list") == 0) return run_list(argv[2]);
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr,
                     "usage:\n"
                     "  gemv_bench --selftest\n"
                     "  gemv_bench --list <gguf_path>\n"
                     "  gemv_bench <gguf_path> <tensor_name> [rows]\n");
        return 2;
    }
    long long rows_arg = -1;
    if (argc == 4) {
        char* end = nullptr;
        rows_arg = std::strtoll(argv[3], &end, 10);
        if (end == argv[3] || rows_arg <= 0) {
            std::fprintf(stderr, "error: rows must be a positive integer\n");
            return 2;
        }
    }
    return run_bench(argv[1], argv[2], rows_arg);
}
