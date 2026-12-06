// qwen4_runtime.hpp -- OS mmap, persistent thread pool, multi-threaded GEMV,
// row dequantization, and vector math primitives for Qwen4-35B-A3B (C++17).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "quant_kernels.hpp"

namespace qwen4 {

// ---- Read-only memory-mapped file (handles >4GB shards cleanly) ------------
class MappedFile {
  public:
    MappedFile() = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    bool open(const std::string& path, std::string& err) {
        close();
#ifdef _WIN32
        HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            err = "CreateFileA failed for: " + path;
            return false;
        }
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hf, &li) || li.QuadPart <= 0) {
            CloseHandle(hf);
            err = "GetFileSizeEx failed or empty file: " + path;
            return false;
        }
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) {
            CloseHandle(hf);
            err = "CreateFileMappingA failed for: " + path;
            return false;
        }
        void* p = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!p) {
            CloseHandle(hm);
            CloseHandle(hf);
            err = "MapViewOfFile failed for: " + path;
            return false;
        }
        hfile_ = hf;
        hmap_ = hm;
        data_ = static_cast<const uint8_t*>(p);
        size_ = static_cast<size_t>(li.QuadPart);
        return true;
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "open failed for: " + path; return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size <= 0) {
            ::close(fd);
            err = "fstat failed or empty file: " + path;
            return false;
        }
        void* p = ::mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            err = "mmap failed for: " + path;
            return false;
        }
        fd_ = fd;
        data_ = static_cast<const uint8_t*>(p);
        size_ = (size_t)st.st_size;
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (data_) { UnmapViewOfFile(data_); data_ = nullptr; }
        if (hmap_) { CloseHandle(hmap_); hmap_ = nullptr; }
        if (hfile_ != INVALID_HANDLE_VALUE) { CloseHandle(hfile_); hfile_ = INVALID_HANDLE_VALUE; }
#else
        if (data_) { ::munmap(const_cast<uint8_t*>(data_), size_); data_ = nullptr; }
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
        size_ = 0;
    }

    const uint8_t* data() const { return data_; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr; }

  private:
#ifdef _WIN32
    HANDLE hfile_ = INVALID_HANDLE_VALUE;
    HANDLE hmap_ = nullptr;
#else
    int fd_ = -1;
#endif
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

// ---- Persistent thread pool ------------------------------------------------
class ThreadPool {
  public:
    explicit ThreadPool(int num_threads = 0) {
        if (num_threads <= 0) {
            unsigned hc = std::thread::hardware_concurrency();
            // Default to physical cores (~half of SMT threads, capped at 12) for memory-bound GEMV.
            num_threads = hc >= 4 ? (int)std::min(8u, std::max(1u, hc / 2)) : (int)std::max(1u, hc);
        }
        nthreads_ = std::max(1, num_threads);
        workers_.reserve((size_t)(nthreads_ - 1));
        for (int i = 1; i < nthreads_; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    ~ThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_.store(true, std::memory_order_release);
            epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    int num_threads() const { return nthreads_; }

    // Execute fn(int start, int end, int tid) across [0, n) using up to nthreads_.
    template <typename Fn>
    void parallel_for(int n, Fn&& fn) {
        if (n <= 0) return;
        if (nthreads_ == 1 || n == 1) {
            fn(0, n, 0);
            return;
        }
        int active = std::min(nthreads_, n);
        std::function<void(int)> task = [&](int tid) {
            if (tid >= active) return;
            int s = (int)((int64_t)n * tid / active);
            int e = (int)((int64_t)n * (tid + 1) / active);
            if (s < e) fn(s, e, tid);
        };
        cur_task_ = &task;
        remaining_.store(nthreads_ - 1, std::memory_order_release);
        uint64_t next_epoch = epoch_.load(std::memory_order_relaxed) + 1;
        epoch_.store(next_epoch, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu_);
            cv_work_.notify_all();
        }
        task(0);
        while (remaining_.load(std::memory_order_acquire) > 0) {
#if defined(_M_X64) || defined(__x86_64__)
            _mm_pause();
#else
            std::this_thread::yield();
#endif
        }
        cur_task_ = nullptr;
    }

  private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            // Brief spin-wait for low-latency back-to-back GEMV dispatches
            int spins = 0;
            while (epoch_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_acquire)) {
                if (++spins > 4096) {
                    sleeping_.fetch_add(1, std::memory_order_seq_cst);
                    if (epoch_.load(std::memory_order_seq_cst) == seen && !stop_.load(std::memory_order_seq_cst)) {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_work_.wait(lk, [&]() {
                            return stop_.load(std::memory_order_acquire) ||
                                   epoch_.load(std::memory_order_acquire) != seen;
                        });
                    }
                    sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                    break;
                }
#if defined(_M_X64) || defined(__x86_64__)
                _mm_pause();
#endif
            }
            if (stop_.load(std::memory_order_acquire)) return;
            seen = epoch_.load(std::memory_order_acquire);
            std::function<void(int)>* task = cur_task_;
            if (task) (*task)(tid);
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    int nthreads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_work_;
    std::atomic<uint64_t> epoch_{0};
    std::atomic<bool> stop_{false};
    std::atomic<int> sleeping_{0};
    std::function<void(int)>* cur_task_ = nullptr;
    std::atomic<int> remaining_{0};
};

// ---- Quant helpers & multi-threaded GEMV -----------------------------------
inline size_t row_byte_size(int type_id, int cols) {
    int epb = 1, bpb = 4;
    if (!qk::quant_block_info(type_id, epb, bpb)) return 0;
    return (size_t)((cols + epb - 1) / epb) * (size_t)bpb;
}

inline void dequantize_row(int type_id, const uint8_t* Wq_row, int cols, float* out) {
    int epb = 1, bpb = 4;
    if (!qk::quant_block_info(type_id, epb, bpb)) {
        std::fill(out, out + cols, 0.0f);
        return;
    }
    const int nb = cols / epb;
    switch (type_id) {
        case qk::QT_F32:
            std::memcpy(out, Wq_row, (size_t)cols * 4);
            return;
        case qk::QT_F16:
            for (int c = 0; c < cols; ++c)
                out[c] = qk::half_to_float(qk::load_u16le(Wq_row + 2 * c));
            return;
        case qk::QT_BF16:
            for (int c = 0; c < cols; ++c)
                out[c] = qk::bf16_to_float(qk::load_u16le(Wq_row + 2 * c));
            return;
        case qk::QT_Q8_0:   qk::dequantize_row_q8_0(Wq_row, nb, out); break;
        case qk::QT_Q4_K:   qk::dequantize_row_q4_k(Wq_row, nb, out); break;
        case qk::QT_Q5_K:   qk::dequantize_row_q5_k(Wq_row, nb, out); break;
        case qk::QT_Q6_K:   qk::dequantize_row_q6_k(Wq_row, nb, out); break;
        case qk::QT_IQ4_NL: qk::dequantize_row_iq4_nl(Wq_row, nb, out); break;
        case qk::QT_IQ4_XS: qk::dequantize_row_iq4_xs(Wq_row, nb, out); break;
        default:
            std::fill(out, out + cols, 0.0f);
            return;
    }
    if (nb * epb < cols) {
        float tmp[256];
        dequantize_row(type_id, Wq_row + (size_t)nb * bpb, epb, tmp);
        for (int c = nb * epb; c < cols; ++c) out[c] = tmp[c - nb * epb];
    }
}

inline void gemv_mt(ThreadPool& pool, int type_id, const uint8_t* Wq,
                    const float* x, float* y, int rows, int cols) {
    if (pool.num_threads() <= 1 || rows < 32 || (int64_t)rows * cols < 32768) {
        qk::gemv(type_id, Wq, x, y, rows, cols);
        return;
    }
    const size_t rbytes = row_byte_size(type_id, cols);
    pool.parallel_for(rows, [&](int r0, int r1, int) {
        qk::gemv(type_id, Wq + (size_t)r0 * rbytes, x, y + r0, r1 - r0, cols);
    });
}

// ---- Vector math primitives ------------------------------------------------
inline float silu_scalar(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_scalar(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

#if QK_HAS_AVX2
// Fast 8-lane exp(x) approximation (~1e-6 rel err) for silu/sigmoid
inline __m256 fast_exp256_ps(__m256 x) {
    x = _mm256_max_ps(_mm256_set1_ps(-88.0f), _mm256_min_ps(_mm256_set1_ps(88.0f), x));
    const __m256 log2e = _mm256_set1_ps(1.44269504089f);
    const __m256 c1 = _mm256_set1_ps(0.693359375f);
    const __m256 c2 = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(fx, c1, x);
    x = _mm256_fnmadd_ps(fx, c2, x);
    __m256 y = _mm256_set1_ps(1.9875691500E-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073E-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894E-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459E-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201E-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), x);
    y = _mm256_add_ps(y, _mm256_set1_ps(1.0f));
    __m256i emm0 = _mm256_cvttps_epi32(fx);
    emm0 = _mm256_add_epi32(emm0, _mm256_set1_epi32(127));
    emm0 = _mm256_slli_epi32(emm0, 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}

inline __m256 fast_sigmoid256_ps(__m256 x) {
    __m256 neg = _mm256_sub_ps(_mm256_setzero_ps(), x);
    return _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp256_ps(neg)));
}

inline __m256 fast_silu256_ps(__m256 x) {
    return _mm256_mul_ps(x, fast_sigmoid256_ps(x));
}
#endif

inline void silu_vec(const float* in, float* out, int n) {
    int i = 0;
#if QK_HAS_AVX2
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, fast_silu256_ps(_mm256_loadu_ps(in + i)));
    }
#endif
    for (; i < n; ++i) out[i] = silu_scalar(in[i]);
}

inline void mul_sigmoid_vec(const float* a, const float* z, float* out, int n) {
    int i = 0;
#if QK_HAS_AVX2
    for (; i + 8 <= n; i += 8) {
        __m256 av = _mm256_loadu_ps(a + i);
        __m256 sv = fast_sigmoid256_ps(_mm256_loadu_ps(z + i));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(av, sv));
    }
#endif
    for (; i < n; ++i) out[i] = a[i] * sigmoid_scalar(z[i]);
}

inline float dot_f32(const float* a, const float* b, int n) {
    float acc = 0.0f;
    int i = 0;
#if QK_HAS_AVX2
    __m256 v = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8)
        v = qk::fmadd256(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), v);
    acc = qk::hsum256_ps(v);
#endif
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

inline void rms_norm(const float* x, const float* w, float* out, int n, float eps,
                     int group = 0, bool broadcast_w = false) {
    if (group <= 0) group = n;
    const int ng = n / group;
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + g * group;
        const float* wg = broadcast_w ? w : (w + g * group);
        float* og = out + g * group;
        float ss = dot_f32(xg, xg, group);
        float inv = 1.0f / std::sqrt(ss / (float)group + eps);
        int i = 0;
#if QK_HAS_AVX2
        __m256 inv_v = _mm256_set1_ps(inv);
        for (; i + 8 <= group; i += 8) {
            __m256 xv = _mm256_loadu_ps(xg + i);
            __m256 wv = _mm256_loadu_ps(wg + i);
            _mm256_storeu_ps(og + i, _mm256_mul_ps(_mm256_mul_ps(xv, inv_v), wv));
        }
#endif
        for (; i < group; ++i) og[i] = xg[i] * inv * wg[i];
    }
}

inline void l2_norm_rows(float* x, int rows, int dim, float eps = 1e-6f, float scale = 1.0f) {
    for (int r = 0; r < rows; ++r) {
        float* xr = x + r * dim;
        float nrm = std::sqrt(dot_f32(xr, xr, dim));
        float inv = scale / std::max(nrm, eps);
        for (int c = 0; c < dim; ++c) xr[c] *= inv;
    }
}

inline void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

}  // namespace qwen4
