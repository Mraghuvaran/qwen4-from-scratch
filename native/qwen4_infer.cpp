// qwen4_infer.cpp -- Pure C++17 from-scratch inference engine for Qwen4-35B-A3B.
//
// Supports any GGUF quantization supported by quant_kernels.hpp (F32, F16, BF16,
// Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS) via zero-copy OS mmap + multi-threaded
// AVX2/FMA/AVX-VNNI/AVX512-VNNI GEMV kernels. No external ML frameworks.
//
// Build (MinGW GCC / Clang):
//   g++ -O3 -march=native -std=c++17 -pthread qwen4_infer.cpp -o qwen4_infer.exe
//
// Usage:
//   qwen4_infer.exe --model <path-to-shard1.gguf> --tokens 248045,872,198,... --max-tokens 64

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf_min.hpp"
#include "qwen4_runtime.hpp"

namespace {

struct TensorView {
    const uint8_t* data = nullptr;
    int type = 0;
    int rows = 0;
    int cols = 0;
    size_t row_bytes = 0;
    uint64_t numel = 0;
};

struct LayerWeights {
    bool is_full_attn = false;
    bool has_ple = false;

    // Hyper-connection
    std::vector<float> hc_attn_norm;
    TensorView hc_attn_down_inject;
    TensorView hc_attn_up;
    std::vector<float> hc_ffn_norm;
    TensorView hc_ffn_down_inject;
    TensorView hc_ffn_up;

    // PLE (layer 1 only)
    TensorView ple_key;
    TensorView ple_value;
    std::vector<float> ple_conv1d;  // [8192 * 4]
    std::vector<float> ple_norm_key;
    std::vector<float> ple_norm_query;
    std::vector<float> ple_norm_conv;

    // GDN (linear_attention)
    TensorView attn_qkv_gate;
    TensorView ssm_beta_alpha;
    std::vector<float> ssm_conv1d;  // [8192 * 4]
    std::vector<float> ssm_a;       // [32]
    std::vector<float> ssm_dt_bias; // [32]
    std::vector<float> ssm_norm;    // [128]
    TensorView ssm_out;

    // Full attention + QSA indexer
    TensorView attn_q;
    TensorView attn_k;
    TensorView attn_v;
    TensorView attn_output;
    std::vector<float> attn_q_norm;
    std::vector<float> attn_k_norm;
    TensorView idx_q_proj;
    TensorView idx_k_proj;
    std::vector<float> idx_q_norm;
    std::vector<float> idx_k_norm;

    // MoE
    TensorView ffn_gate_inp;
    std::vector<float> ffn_gate_inp_shexp;
    TensorView ffn_gate_exps;
    TensorView ffn_up_exps;
    TensorView ffn_down_exps;
    size_t exp_gate_bytes = 0;
    size_t exp_up_bytes = 0;
    size_t exp_down_bytes = 0;

    TensorView ffn_gate_shexp;
    TensorView ffn_up_shexp;
    TensorView ffn_down_shexp;
};

struct LayerState {
    // GDN state
    std::vector<float> S;         // [32 * 128 * 128]
    std::vector<float> conv_hist; // [3 * 8192]

    // PLE state (layer 1)
    std::vector<float> ple_conv_hist; // [9 * 8192]

    // Full attention KV + QSA indexer cache
    std::vector<float> K;       // [2 * max_pos * 256]
    std::vector<float> V;       // [2 * max_pos * 256]
    std::vector<float> idx_raw; // [pos * 128]
    std::vector<float> compK;   // [G * 128]
};

class Qwen4Model {
  public:
    static constexpr int H = 2048;
    static constexpr int HC = 4;
    static constexpr int NLAYERS = 40;
    static constexpr int HEADS = 16;
    static constexpr int KVHEADS = 2;
    static constexpr int HEAD_DIM = 256;
    static constexpr int ROT_DIM = 64;
    static constexpr int TOPK = 8;
    static constexpr int EXPERTS_N = 256;
    static constexpr int INTER = 512;
    static constexpr int VOCAB = 248320;
    static constexpr float EPS = 1e-6f;
    static constexpr int EOS_ID = 248044;

    bool load(const std::string& shard1_path, int max_pos, int num_threads, std::string& err) {
        max_pos_ = max_pos;
        pool_ = std::make_unique<qwen4::ThreadPool>(num_threads);

        if (!gguf::read_header_file(shard1_path, hdr1_, err)) return false;
        if (!mf1_.open(shard1_path, err)) return false;

        for (const auto& t : hdr1_.tensors) map1_[t.name] = &t;

        // Try loading shard 2 (PLE n-gram table) if filename contains "00001"
        std::string shard2_path = shard1_path;
        size_t pos1 = shard2_path.rfind("00001");
        if (pos1 != std::string::npos) {
            shard2_path.replace(pos1, 5, "00002");
            FILE* testf = std::fopen(shard2_path.c_str(), "rb");
            if (testf) {
                std::fclose(testf);
                std::string err2;
                if (gguf::read_header_file(shard2_path, hdr2_, err2) && mf2_.open(shard2_path, err2)) {
                    for (const auto& t : hdr2_.tensors) {
                        if (t.name.find("per_layer") != std::string::npos) {
                            ple_table_ = make_view(mf2_, hdr2_, t);
                            has_ple_ = true;
                            break;
                        }
                    }
                }
            }
        }

        if (hdr1_.ple_multipliers.size() < 3 || hdr1_.ple_head_vocab_sizes.size() < 16 ||
            hdr1_.ple_head_offsets.size() < 16) {
            has_ple_ = false;
        }

        // Precompute RoPE tables (rot_dim / 2 = 32)
        const int half_rot = ROT_DIM / 2;
        cos_t_.resize((size_t)max_pos_ * half_rot);
        sin_t_.resize((size_t)max_pos_ * half_rot);
        std::vector<double> inv_freq(half_rot);
        for (int i = 0; i < half_rot; ++i) {
            inv_freq[i] = std::pow(1e7, -2.0 * i / (double)ROT_DIM);
        }
        for (int p = 0; p < max_pos_; ++p) {
            for (int i = 0; i < half_rot; ++i) {
                double ang = (double)p * inv_freq[i];
                cos_t_[(size_t)p * half_rot + i] = (float)std::cos(ang);
                sin_t_[(size_t)p * half_rot + i] = (float)std::sin(ang);
            }
        }

        // Bind global tensors
        if (!get_view("token_embd.weight", token_embd_, err)) return false;
        if (!get_view("output.weight", output_weight_, err)) return false;
        if (!get_vec("output_hc_norm.weight", output_hc_norm_, err)) return false;
        if (!get_view("output_hc_down.weight", output_hc_down_, err)) return false;
        if (!get_view("output_hc_up.weight", output_hc_up_, err)) return false;

        // Bind 40 layers
        layers_.resize(NLAYERS);
        for (int li = 0; li < NLAYERS; ++li) {
            LayerWeights& L = layers_[li];
            std::string p = "blk." + std::to_string(li) + ".";
            L.is_full_attn = ((li + 1) % 4 == 0);
            L.has_ple = (li == 1 && has_ple_);

            if (!get_vec(p + "hc_attn_norm.weight", L.hc_attn_norm, err)) return false;
            if (!get_view(p + "hc_attn_down_inject.weight", L.hc_attn_down_inject, err)) return false;
            if (!get_view(p + "hc_attn_up.weight", L.hc_attn_up, err)) return false;
            if (!get_vec(p + "hc_ffn_norm.weight", L.hc_ffn_norm, err)) return false;
            if (!get_view(p + "hc_ffn_down_inject.weight", L.hc_ffn_down_inject, err)) return false;
            if (!get_view(p + "hc_ffn_up.weight", L.hc_ffn_up, err)) return false;

            if (L.has_ple) {
                if (!get_view(p + "ple_key.weight", L.ple_key, err)) return false;
                if (!get_view(p + "ple_value.weight", L.ple_value, err)) return false;
                if (!get_vec(p + "ple_conv1d.weight", L.ple_conv1d, err)) return false;
                if (!get_vec(p + "ple_norm_key.weight", L.ple_norm_key, err)) return false;
                if (!get_vec(p + "ple_norm_query.weight", L.ple_norm_query, err)) return false;
                if (!get_vec(p + "ple_norm_conv.weight", L.ple_norm_conv, err)) return false;
            }

            if (!L.is_full_attn) {
                if (!get_view(p + "attn_qkv_gate.weight", L.attn_qkv_gate, err)) return false;
                if (!get_view(p + "ssm_beta_alpha.weight", L.ssm_beta_alpha, err)) return false;
                if (!get_vec(p + "ssm_conv1d.weight", L.ssm_conv1d, err)) return false;
                if (!get_vec(p + "ssm_a", L.ssm_a, err)) return false;
                if (!get_vec(p + "ssm_dt.bias", L.ssm_dt_bias, err)) return false;
                if (!get_vec(p + "ssm_norm.weight", L.ssm_norm, err)) return false;
                if (!get_view(p + "ssm_out.weight", L.ssm_out, err)) return false;
            } else {
                if (!get_view(p + "attn_q.weight", L.attn_q, err)) return false;
                if (!get_view(p + "attn_k.weight", L.attn_k, err)) return false;
                if (!get_view(p + "attn_v.weight", L.attn_v, err)) return false;
                if (!get_view(p + "attn_output.weight", L.attn_output, err)) return false;
                if (!get_vec(p + "attn_q_norm.weight", L.attn_q_norm, err)) return false;
                if (!get_vec(p + "attn_k_norm.weight", L.attn_k_norm, err)) return false;
                if (!get_view(p + "indexer.q_proj.weight", L.idx_q_proj, err)) return false;
                if (!get_view(p + "indexer.k_proj.weight", L.idx_k_proj, err)) return false;
                if (!get_vec(p + "indexer.q_norm.weight", L.idx_q_norm, err)) return false;
                if (!get_vec(p + "indexer.k_norm.weight", L.idx_k_norm, err)) return false;
            }

            if (!get_view(p + "ffn_gate_inp.weight", L.ffn_gate_inp, err)) return false;
            if (!get_vec(p + "ffn_gate_inp_shexp.weight", L.ffn_gate_inp_shexp, err)) return false;
            if (!get_view(p + "ffn_gate_exps.weight", L.ffn_gate_exps, err)) return false;
            if (!get_view(p + "ffn_up_exps.weight", L.ffn_up_exps, err)) return false;
            if (!get_view(p + "ffn_down_exps.weight", L.ffn_down_exps, err)) return false;
            L.exp_gate_bytes = (size_t)INTER * L.ffn_gate_exps.row_bytes;
            L.exp_up_bytes = (size_t)INTER * L.ffn_up_exps.row_bytes;
            L.exp_down_bytes = (size_t)H * L.ffn_down_exps.row_bytes;

            if (!get_view(p + "ffn_gate_shexp.weight", L.ffn_gate_shexp, err)) return false;
            if (!get_view(p + "ffn_up_shexp.weight", L.ffn_up_shexp, err)) return false;
            if (!get_view(p + "ffn_down_shexp.weight", L.ffn_down_shexp, err)) return false;
        }

        // Allocate state & scratch buffers
        states_.resize(NLAYERS);
        for (int li = 0; li < NLAYERS; ++li) {
            if (!layers_[li].is_full_attn) {
                states_[li].S.resize(32 * 128 * 128);
                states_[li].conv_hist.resize(3 * 8192);
            } else {
                states_[li].K.resize((size_t)KVHEADS * max_pos_ * HEAD_DIM);
                states_[li].V.resize((size_t)KVHEADS * max_pos_ * HEAD_DIM);
            }
            if (li == 1) {
                states_[li].ple_conv_hist.resize(9 * 8192);
            }
        }
        reset();
        return true;
    }

    void reset() {
        tok_hist_.clear();
        for (int li = 0; li < NLAYERS; ++li) {
            auto& st = states_[li];
            std::fill(st.S.begin(), st.S.end(), 0.0f);
            std::fill(st.conv_hist.begin(), st.conv_hist.end(), 0.0f);
            std::fill(st.ple_conv_hist.begin(), st.ple_conv_hist.end(), 0.0f);
            std::fill(st.K.begin(), st.K.end(), 0.0f);
            std::fill(st.V.begin(), st.V.end(), 0.0f);
            st.idx_raw.clear();
            st.compK.clear();
        }
    }

    bool has_ple() const { return has_ple_; }
    int num_threads() const { return pool_->num_threads(); }
    std::string variant = "default";

    void warm_mmap() {
        volatile uint64_t sink = 0;
        const size_t stride = 4096;
        const size_t n = mf1_.size();
        const uint8_t* p = mf1_.data();
        pool_->parallel_for(pool_->num_threads(), [&](int s, int e, int tid) {
            (void)s; (void)e;
            size_t start = (n * (size_t)tid) / (size_t)pool_->num_threads();
            size_t end = (n * (size_t)(tid + 1)) / (size_t)pool_->num_threads();
            uint64_t local = 0;
            for (size_t off = start; off < end; off += stride) {
                local += p[off];
            }
            sink += local;
        });
    }

    struct Profile {
        double emb_ms = 0, ple_ms = 0, hc_ms = 0, gdn_ms = 0, attn_ms = 0, moe_ms = 0, lm_ms = 0;
        double moe_router_ms = 0, moe_exps_ms = 0, moe_sh_ms = 0;
        int steps = 0;
    };
    Profile prof;

    const std::vector<float>& step(int tok, int pos) {
        using clk = std::chrono::steady_clock;
        auto us = [](clk::time_point a, clk::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        auto t0 = clk::now();
        tok_hist_.push_back(tok);

        float emb[H];
        qwen4::dequantize_row(token_embd_.type,
                              token_embd_.data + (size_t)tok * token_embd_.row_bytes,
                              H, emb);

        float hyper[HC * H];
        for (int c = 0; c < HC; ++c) {
            std::memcpy(hyper + c * H, emb, sizeof(float) * H);
        }
        auto t1 = clk::now();
        prof.emb_ms += us(t0, t1);

        float mixed[H], inj[HC], y[H];
        for (int li = 0; li < NLAYERS; ++li) {
            const LayerWeights& L = layers_[li];
            LayerState& st = states_[li];

            if (L.has_ple && variant != "ple_off") {
                auto tp0 = clk::now();
                apply_ple(hyper, L, st);
                prof.ple_ms += us(tp0, clk::now());
            }

            auto th0 = clk::now();
            gated_residual(hyper, L.hc_attn_norm.data(), L.hc_attn_down_inject, L.hc_attn_up,
                           mixed, inj, false);
            auto th1 = clk::now();
            prof.hc_ms += us(th0, th1);

            auto ta0 = clk::now();
            if (!L.is_full_attn) {
                run_gdn(mixed, L, st, y);
                prof.gdn_ms += us(ta0, clk::now());
            } else {
                run_full_attn(mixed, pos, L, st, y);
                prof.attn_ms += us(ta0, clk::now());
            }

            for (int c = 0; c < HC; ++c) {
                float scale = inj[c];
                float* hc_dst = hyper + c * H;
                for (int j = 0; j < H; ++j) hc_dst[j] += y[j] * scale;
            }

            auto th2 = clk::now();
            gated_residual(hyper, L.hc_ffn_norm.data(), L.hc_ffn_down_inject, L.hc_ffn_up,
                           mixed, inj, false);
            prof.hc_ms += us(th2, clk::now());

            auto tm0 = clk::now();
            run_moe(mixed, L, y);
            prof.moe_ms += us(tm0, clk::now());

            for (int c = 0; c < HC; ++c) {
                float scale = inj[c];
                float* hc_dst = hyper + c * H;
                for (int j = 0; j < H; ++j) hc_dst[j] += y[j] * scale;
            }
        }

        auto thf = clk::now();
        gated_residual(hyper, output_hc_norm_.data(), output_hc_down_, output_hc_up_,
                       mixed, nullptr, true);
        auto tlm0 = clk::now();
        prof.hc_ms += us(thf, tlm0);

        logits_.resize(VOCAB);
        qwen4::gemv_mt(*pool_, output_weight_.type, output_weight_.data, mixed, logits_.data(), VOCAB, H);
        prof.lm_ms += us(tlm0, clk::now());
        prof.steps++;
        return logits_;
    }

  private:
    TensorView make_view(const qwen4::MappedFile& mf, const gguf::Header& hdr, const gguf::TensorInfo& t) {
        TensorView v;
        v.data = mf.data() + hdr.data_start + t.offset;
        v.type = (int)t.type;
        v.cols = (int)t.gemv_cols();
        v.rows = (int)t.gemv_rows();
        v.row_bytes = qwen4::row_byte_size(v.type, v.cols);
        v.numel = t.numel();
        return v;
    }

    bool get_view(const std::string& name, TensorView& out, std::string& err) {
        auto it = map1_.find(name);
        if (it == map1_.end()) {
            err = "missing tensor in GGUF: " + name;
            return false;
        }
        out = make_view(mf1_, hdr1_, *it->second);
        return true;
    }

    bool get_vec(const std::string& name, std::vector<float>& out, std::string& err) {
        TensorView v;
        if (!get_view(name, v, err)) return false;
        out.resize((size_t)v.numel);
        if (v.type == qk::QT_F32) {
            std::memcpy(out.data(), v.data, (size_t)v.numel * 4);
        } else {
            for (int r = 0; r < v.rows; ++r) {
                qwen4::dequantize_row(v.type, v.data + (size_t)r * v.row_bytes,
                                      v.cols, out.data() + (size_t)r * v.cols);
            }
        }
        return true;
    }

    void apply_rope(float* x, int n_heads, int hdim, int pos) const {
        const int half_rot = ROT_DIM / 2;
        const float* cos = cos_t_.data() + (size_t)pos * half_rot;
        const float* sin = sin_t_.data() + (size_t)pos * half_rot;
        if (variant == "rope_half") {
            for (int h = 0; h < n_heads; ++h) {
                float* xh = x + h * hdim;
                for (int i = 0; i < half_rot; ++i) {
                    float x0 = xh[i];
                    float x1 = xh[i + half_rot];
                    float c = cos[i], s = sin[i];
                    xh[i] = x0 * c - x1 * s;
                    xh[i + half_rot] = x1 * c + x0 * s;
                }
            }
            return;
        }
        for (int h = 0; h < n_heads; ++h) {
            float* xh = x + h * hdim;
            for (int i = 0; i < half_rot; ++i) {
                float x0 = xh[2 * i];
                float x1 = xh[2 * i + 1];
                float c = cos[i], s = sin[i];
                xh[2 * i] = x0 * c - x1 * s;
                xh[2 * i + 1] = x1 * c + x0 * s;
            }
        }
    }

    void gated_residual(const float* hyper, const float* norm_w,
                        const TensorView& dinj, const TensorView& up,
                        float* mixed_out, float* inj_out, bool final) {
        float normed[HC * H];
        qwen4::rms_norm(hyper, norm_w, normed, HC * H, EPS, H);

        float down_all[260];
        const int dinj_rows = final ? 256 : 260;
        qwen4::gemv_mt(*pool_, dinj.type, dinj.data, normed, down_all, dinj_rows, HC * H);
        const float inv_hc = 1.0f / (float)HC;
        const int down_off = (!final && variant == "hc_inj_first") ? 4 : 0;
        const int inj_off = (variant == "hc_inj_first") ? 0 : 256;
        for (int i = 0; i < 256; ++i) down_all[down_off + i] = qwen4::silu_scalar(down_all[down_off + i] * inv_hc);

        float mixw[HC * H];
        qwen4::gemv_mt(*pool_, up.type, up.data, down_all + down_off, mixw, HC * H, 256);

        std::fill(mixed_out, mixed_out + H, 0.0f);
        for (int c = 0; c < HC; ++c) {
            const float* nc = normed + c * H;
            const float* mc = mixw + c * H;
            int j = 0;
#if QK_HAS_AVX2
            for (; j + 8 <= H; j += 8) {
                __m256 mv = qwen4::fast_sigmoid256_ps(_mm256_loadu_ps(mc + j));
                __m256 nv = _mm256_loadu_ps(nc + j);
                __m256 acc = _mm256_loadu_ps(mixed_out + j);
                _mm256_storeu_ps(mixed_out + j, qk::fmadd256(mv, nv, acc));
            }
#endif
            for (; j < H; ++j) mixed_out[j] += qwen4::sigmoid_scalar(mc[j]) * nc[j];
        }
        if (variant != "hc_sum") {
            for (int j = 0; j < H; ++j) mixed_out[j] *= inv_hc;
        }

        if (!final && inj_out) {
            for (int c = 0; c < HC; ++c) {
                inj_out[c] = 2.0f * qwen4::sigmoid_scalar(down_all[inj_off + c] * inv_hc);
            }
        }
    }

    void apply_ple(float* hyper, const LayerWeights& L, LayerState& st) {
        int seg_start = 0;
        for (int i = 0; i < (int)tok_hist_.size(); ++i) {
            if (tok_hist_[i] == EOS_ID) seg_start = i + 1;
        }
        auto shifted = [&](int s) -> int64_t {
            int idx = (int)tok_hist_.size() - 1 - s;
            return idx >= seg_start ? (int64_t)tok_hist_[idx] : (int64_t)EOS_ID;
        };
        uint64_t s0 = (uint64_t)shifted(0);
        uint64_t s1 = (uint64_t)shifted(1);
        uint64_t s2 = (uint64_t)shifted(2);
        uint64_t u2 = (s0 * (uint64_t)hdr1_.ple_multipliers[0]) ^
                      (s1 * (uint64_t)hdr1_.ple_multipliers[1]);
        uint64_t u3 = u2 ^ (s2 * (uint64_t)hdr1_.ple_multipliers[2]);

        auto py_mod = [](int64_t a, int64_t m) -> int64_t {
            int64_t r = a % m;
            return r < 0 ? r + m : r;
        };

        float emb[H];
        for (int h = 0; h < 16; ++h) {
            int64_t row_id = 0;
            if (variant == "ple_u64") {
                uint64_t u = (h < 8) ? u2 : u3;
                row_id = (int64_t)(u % (uint64_t)hdr1_.ple_head_vocab_sizes[h]) + hdr1_.ple_head_offsets[h];
            } else {
                int64_t u = (h < 8) ? (int64_t)u2 : (int64_t)u3;
                row_id = py_mod(u, hdr1_.ple_head_vocab_sizes[h]) + hdr1_.ple_head_offsets[h];
            }
            qwen4::dequantize_row(ple_table_.type,
                                  ple_table_.data + (size_t)row_id * ple_table_.row_bytes,
                                  ple_table_.cols, emb + h * ple_table_.cols);
        }

        float key_raw[HC * H], key[HC * H], value[H], query[HC * H];
        qwen4::gemv_mt(*pool_, L.ple_key.type, L.ple_key.data, emb, key_raw, HC * H, H);
        qwen4::rms_norm(key_raw, L.ple_norm_key.data(), key, HC * H, EPS, H);
        qwen4::gemv_mt(*pool_, L.ple_value.type, L.ple_value.data, emb, value, H, H);
        qwen4::rms_norm(hyper, L.ple_norm_query.data(), query, HC * H, EPS, H);

        float gated[HC * H];
        const float inv_sqrt_h = 1.0f / std::sqrt((float)H);
        for (int c = 0; c < HC; ++c) {
            float g = qwen4::dot_f32(key + c * H, query + c * H, H) * inv_sqrt_h;
            float gate = std::copysign(std::sqrt(std::max(std::abs(g), 1e-6f)), g);
            float sg = qwen4::sigmoid_scalar(gate);
            for (int j = 0; j < H; ++j) gated[c * H + j] = sg * value[j];
        }

        float gated_normed[HC * H];
        qwen4::rms_norm(gated, L.ple_norm_conv.data(), gated_normed, HC * H, EPS, H);

        float* hist9 = st.ple_conv_hist.data();
        const float* w = L.ple_conv1d.data();
        const float* h2 = hist9 + 2 * (HC * H);
        const float* h5 = hist9 + 5 * (HC * H);
        const float* h8 = hist9 + 8 * (HC * H);

        const bool conv_rev = (variant == "ple_conv_rev");
        const float* base_g = (variant == "ple_norm_out") ? gated_normed : gated;
        for (int j = 0; j < HC * H; ++j) {
            float conv_out = conv_rev
                ? (w[j * 4 + 3] * gated_normed[j] + w[j * 4 + 2] * h2[j] + w[j * 4 + 1] * h5[j] + w[j * 4 + 0] * h8[j])
                : (w[j * 4 + 0] * gated_normed[j] + w[j * 4 + 1] * h2[j] + w[j * 4 + 2] * h5[j] + w[j * 4 + 3] * h8[j]);
            hyper[j] += base_g[j] + qwen4::silu_scalar(conv_out);
        }

        for (int i = 8; i > 0; --i) {
            std::memcpy(hist9 + i * (HC * H), hist9 + (i - 1) * (HC * H), sizeof(float) * HC * H);
        }
        std::memcpy(hist9, gated_normed, sizeof(float) * HC * H);
    }

    void run_gdn(const float* x, const LayerWeights& L, LayerState& st, float* y_out) {
        float qkvz[12288];
        qwen4::gemv_mt(*pool_, L.attn_qkv_gate.type, L.attn_qkv_gate.data, x, qkvz, 12288, H);
        const float* u = (variant == "z_first") ? (qkvz + 4096) : qkvz;
        const float* z = (variant == "z_first") ? qkvz : (qkvz + 8192);

        float* h0 = st.conv_hist.data();
        float* h1 = h0 + 8192;
        float* h2 = h1 + 8192;
        const float* conv = L.ssm_conv1d.data();

        float qkv[8192];
        if (variant == "gdn_conv_direct") {
            for (int j = 0; j < 8192; ++j) {
                float cu = conv[j * 4 + 0] * u[j] +
                           conv[j * 4 + 1] * h0[j] +
                           conv[j * 4 + 2] * h1[j] +
                           conv[j * 4 + 3] * h2[j];
                qkv[j] = qwen4::silu_scalar(cu);
            }
        } else {
            int j = 0;
#if QK_HAS_AVX2
            for (; j + 8 <= 8192; j += 8) {
                float cu_arr[8];
                for (int k = 0; k < 8; ++k) {
                    const float* ck = conv + (j + k) * 4;
                    cu_arr[k] = ck[3] * u[j + k] + ck[2] * h0[j + k] + ck[1] * h1[j + k] + ck[0] * h2[j + k];
                }
                _mm256_storeu_ps(qkv + j, qwen4::fast_silu256_ps(_mm256_loadu_ps(cu_arr)));
            }
#endif
            for (; j < 8192; ++j) {
                float cu = conv[j * 4 + 3] * u[j] +
                           conv[j * 4 + 2] * h0[j] +
                           conv[j * 4 + 1] * h1[j] +
                           conv[j * 4 + 0] * h2[j];
                qkv[j] = qwen4::silu_scalar(cu);
            }
        }
        std::memcpy(h2, h1, sizeof(float) * 8192);
        std::memcpy(h1, h0, sizeof(float) * 8192);
        std::memcpy(h0, u, sizeof(float) * 8192);

        float q_buf[2048], k_buf[2048], v_buf[4096];
        float* q = qkv;
        float* k = qkv + 2048;
        float* v = qkv + 4096;
        if (variant == "gdn_qkv_interleave") {
            for (int h = 0; h < 16; ++h) {
                std::memcpy(q_buf + h * 128, qkv + h * 512, sizeof(float) * 128);
                std::memcpy(k_buf + h * 128, qkv + h * 512 + 128, sizeof(float) * 128);
                std::memcpy(v_buf + h * 256, qkv + h * 512 + 256, sizeof(float) * 256);
            }
            q = q_buf; k = k_buf; v = v_buf;
        }

        float ba[64];
        qwen4::gemv_mt(*pool_, L.ssm_beta_alpha.type, L.ssm_beta_alpha.data, x, ba, 64, H);

        float beta[32], g[32];
        for (int h = 0; h < 32; ++h) {
            float b_raw = (variant == "gdn_ba_interleave") ? ba[2 * h] : ba[h];
            float a_raw = (variant == "gdn_ba_interleave") ? ba[2 * h + 1] : ba[32 + h];
            beta[h] = qwen4::sigmoid_scalar(b_raw);
            float ax = a_raw + L.ssm_dt_bias[h];
            float sp = (ax > 20.0f) ? ax : std::log1p(std::exp(ax));
            g[h] = L.ssm_a[h] * sp;
        }

        qwen4::l2_norm_rows(q, 16, 128, EPS, 1.0f / std::sqrt(128.0f));
        qwen4::l2_norm_rows(k, 16, 128, EPS, 1.0f);

        float out_all[32 * 128];
        pool_->parallel_for(32, [&](int hs, int he, int) {
            for (int h = hs; h < he; ++h) {
                int kh = h % 16;
                const float* qh = q + kh * 128;
                const float* kh_p = k + kh * 128;
                const float* vh = v + h * 128;
                float* S = st.S.data() + h * (128 * 128);
                float decay = std::exp(g[h]);
                float bh = beta[h];

                float pred[128] = {};
                for (int d = 0; d < 128; ++d) {
                    float kd = kh_p[d];
                    float* Sd = S + d * 128;
                    int j = 0;
#if QK_HAS_AVX2
                    __m256 dv = _mm256_set1_ps(decay);
                    __m256 kv = _mm256_set1_ps(kd);
                    for (; j + 8 <= 128; j += 8) {
                        __m256 sv = _mm256_mul_ps(_mm256_loadu_ps(Sd + j), dv);
                        _mm256_storeu_ps(Sd + j, sv);
                        __m256 pv = _mm256_loadu_ps(pred + j);
                        _mm256_storeu_ps(pred + j, qk::fmadd256(kv, sv, pv));
                    }
#endif
                    for (; j < 128; ++j) {
                        Sd[j] *= decay;
                        pred[j] += kd * Sd[j];
                    }
                }

                float delta[128];
                for (int j = 0; j < 128; ++j) delta[j] = (vh[j] - pred[j]) * bh;

                float oh[128] = {};
                for (int d = 0; d < 128; ++d) {
                    float kd = kh_p[d];
                    float qd = qh[d];
                    float* Sd = S + d * 128;
                    int j = 0;
#if QK_HAS_AVX2
                    __m256 kv = _mm256_set1_ps(kd);
                    __m256 qv = _mm256_set1_ps(qd);
                    for (; j + 8 <= 128; j += 8) {
                        __m256 sv = qk::fmadd256(kv, _mm256_loadu_ps(delta + j), _mm256_loadu_ps(Sd + j));
                        _mm256_storeu_ps(Sd + j, sv);
                        __m256 ov = _mm256_loadu_ps(oh + j);
                        _mm256_storeu_ps(oh + j, qk::fmadd256(qv, sv, ov));
                    }
#endif
                    for (; j < 128; ++j) {
                        Sd[j] += kd * delta[j];
                        oh[j] += qd * Sd[j];
                    }
                }

                float normed_h[128];
                qwen4::rms_norm(oh, L.ssm_norm.data(), normed_h, 128, EPS, 128);
                if (variant == "gdn_silu_z") {
                    const float* zh = z + h * 128;
                    float* dst = out_all + h * 128;
                    for (int j = 0; j < 128; ++j) dst[j] = normed_h[j] * qwen4::silu_scalar(zh[j]);
                } else {
                    qwen4::mul_sigmoid_vec(normed_h, z + h * 128, out_all + h * 128, 128);
                }
            }
        });

        qwen4::gemv_mt(*pool_, L.ssm_out.type, L.ssm_out.data, out_all, y_out, H, 4096);
    }

    void run_full_attn(const float* x, int pos, const LayerWeights& L, LayerState& st, float* y_out) {
        float qg[8192];
        qwen4::gemv_mt(*pool_, L.attn_q.type, L.attn_q.data, x, qg, 8192, H);

        float q[HEADS * HEAD_DIM], gate[HEADS * HEAD_DIM];
        if (variant == "attn_q_block") {
            std::memcpy(q, qg, sizeof(float) * HEADS * HEAD_DIM);
            std::memcpy(gate, qg + HEADS * HEAD_DIM, sizeof(float) * HEADS * HEAD_DIM);
        } else {
            for (int h = 0; h < HEADS; ++h) {
                std::memcpy(q + h * HEAD_DIM, qg + h * 512, sizeof(float) * HEAD_DIM);
                std::memcpy(gate + h * HEAD_DIM, qg + h * 512 + 256, sizeof(float) * HEAD_DIM);
            }
        }
        qwen4::rms_norm(q, L.attn_q_norm.data(), q, HEADS * HEAD_DIM, EPS, HEAD_DIM, true);

        float k_raw[KVHEADS * HEAD_DIM], k[KVHEADS * HEAD_DIM], v[KVHEADS * HEAD_DIM];
        qwen4::gemv_mt(*pool_, L.attn_k.type, L.attn_k.data, x, k_raw, KVHEADS * HEAD_DIM, H);
        qwen4::rms_norm(k_raw, L.attn_k_norm.data(), k, KVHEADS * HEAD_DIM, EPS, HEAD_DIM, true);
        qwen4::gemv_mt(*pool_, L.attn_v.type, L.attn_v.data, x, v, KVHEADS * HEAD_DIM, H);

        apply_rope(q, HEADS, HEAD_DIM, pos);
        apply_rope(k, KVHEADS, HEAD_DIM, pos);

        for (int kv = 0; kv < KVHEADS; ++kv) {
            std::memcpy(st.K.data() + ((size_t)kv * max_pos_ + pos) * HEAD_DIM,
                        k + kv * HEAD_DIM, sizeof(float) * HEAD_DIM);
            std::memcpy(st.V.data() + ((size_t)kv * max_pos_ + pos) * HEAD_DIM,
                        v + kv * HEAD_DIM, sizeof(float) * HEAD_DIM);
        }

        // QSA indexer
        float qi_raw[4 * 128], qi[4 * 128], ki_raw[128];
        qwen4::gemv_mt(*pool_, L.idx_q_proj.type, L.idx_q_proj.data, x, qi_raw, 512, H);
        qwen4::rms_norm(qi_raw, L.idx_q_norm.data(), qi, 512, EPS, 128, true);
        apply_rope(qi, 4, 128, pos);

        qwen4::gemv_mt(*pool_, L.idx_k_proj.type, L.idx_k_proj.data, x, ki_raw, 128, H);
        st.idx_raw.insert(st.idx_raw.end(), ki_raw, ki_raw + 128);

        if ((pos + 1) % 4 == 0) {
            float grp[128] = {};
            const float* base = st.idx_raw.data() + (size_t)(pos - 3) * 128;
            for (int t = 0; t < 4; ++t) {
                for (int d = 0; d < 128; ++d) grp[d] += 0.25f * base[t * 128 + d];
            }
            float kc[128];
            qwen4::rms_norm(grp, L.idx_k_norm.data(), kc, 128, EPS, 128);
            apply_rope(kc, 1, 128, pos - 3);
            st.compK.insert(st.compK.end(), kc, kc + 128);
        }

        const int G = (int)(st.compK.size() / 128);
        std::vector<int> sel;
        if (G > 0) {
            int bg = std::min(512, G);
            if (bg < G) {
                std::vector<std::pair<float, int>> sc(G);
                const float inv_s = 1.0f / std::sqrt(128.0f);
                for (int g = 0; g < G; ++g) {
                    const float* ck = st.compK.data() + (size_t)g * 128;
                    float sum = 0.0f;
                    for (int h = 0; h < 4; ++h) {
                        float d = qwen4::dot_f32(qi + h * 128, ck, 128);
                        if (d > 0.0f) sum += d;
                    }
                    sc[g] = {sum * inv_s, g};
                }
                std::nth_element(sc.begin(), sc.begin() + bg, sc.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                sel.reserve((size_t)bg * 4 + 4);
                for (int i = 0; i < bg; ++i) {
                    int g = sc[i].second;
                    for (int t = 0; t < 4; ++t) sel.push_back(4 * g + t);
                }
            } else {
                sel.reserve((size_t)pos + 1);
                for (int t = 0; t < G * 4; ++t) sel.push_back(t);
            }
        }
        for (int t = G * 4; t <= pos; ++t) sel.push_back(t);

        const int n_sel = (int)sel.size();
        const float attn_scale = 1.0f / std::sqrt((float)HEAD_DIM);
        float out[HEADS * HEAD_DIM];
        std::vector<float> scores(n_sel);

        for (int kv = 0; kv < KVHEADS; ++kv) {
            const float* Kkv = st.K.data() + (size_t)kv * max_pos_ * HEAD_DIM;
            const float* Vkv = st.V.data() + (size_t)kv * max_pos_ * HEAD_DIM;
            for (int gh = 0; gh < 8; ++gh) {
                int h = kv * 8 + gh;
                const float* qh = q + h * HEAD_DIM;
                for (int si = 0; si < n_sel; ++si) {
                    scores[si] = qwen4::dot_f32(qh, Kkv + (size_t)sel[si] * HEAD_DIM, HEAD_DIM) * attn_scale;
                }
                qwen4::softmax_inplace(scores.data(), n_sel);
                float* oh = out + h * HEAD_DIM;
                std::fill(oh, oh + HEAD_DIM, 0.0f);
                for (int si = 0; si < n_sel; ++si) {
                    float w = scores[si];
                    const float* vh = Vkv + (size_t)sel[si] * HEAD_DIM;
                    for (int d = 0; d < HEAD_DIM; ++d) oh[d] += w * vh[d];
                }
            }
        }

        qwen4::mul_sigmoid_vec(out, gate, out, HEADS * HEAD_DIM);
        qwen4::gemv_mt(*pool_, L.attn_output.type, L.attn_output.data, out, y_out, H, HEADS * HEAD_DIM);
    }

    void run_moe(const float* x, const LayerWeights& L, float* y_out) {
        using clk = std::chrono::steady_clock;
        auto t0 = clk::now();
        float router_logits[EXPERTS_N];
        qwen4::gemv_mt(*pool_, L.ffn_gate_inp.type, L.ffn_gate_inp.data, x, router_logits, EXPERTS_N, H);
        qwen4::softmax_inplace(router_logits, EXPERTS_N);

        std::pair<float, int> top[EXPERTS_N];
        for (int e = 0; e < EXPERTS_N; ++e) top[e] = {router_logits[e], e};
        std::nth_element(top, top + TOPK, top + EXPERTS_N,
                         [](const auto& a, const auto& b) { return a.first > b.first; });

        float wsum = 0.0f;
        for (int i = 0; i < TOPK; ++i) wsum += top[i].first;
        float inv_wsum = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        auto t1 = clk::now();
        prof.moe_router_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::fill(y_out, y_out + H, 0.0f);
        float exp_out[TOPK][H];
        pool_->parallel_for(TOPK, [&](int is, int ie, int) {
            float g_buf[INTER], u_buf[INTER];
            for (int i = is; i < ie; ++i) {
                int e = top[i].second;
                const uint8_t* gp = L.ffn_gate_exps.data + (size_t)e * L.exp_gate_bytes;
                const uint8_t* up = L.ffn_up_exps.data + (size_t)e * L.exp_up_bytes;
                const uint8_t* dp = L.ffn_down_exps.data + (size_t)e * L.exp_down_bytes;

                qk::gemv(L.ffn_gate_exps.type, gp, x, g_buf, INTER, H);
                qk::gemv(L.ffn_up_exps.type, up, x, u_buf, INTER, H);
                for (int j = 0; j < INTER; ++j) g_buf[j] = qwen4::silu_scalar(g_buf[j]) * u_buf[j];
                qk::gemv(L.ffn_down_exps.type, dp, g_buf, exp_out[i], H, INTER);
            }
        });
        for (int i = 0; i < TOPK; ++i) {
            float wt = top[i].first * inv_wsum;
            for (int j = 0; j < H; ++j) y_out[j] += wt * exp_out[i][j];
        }
        auto t2 = clk::now();
        prof.moe_exps_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();

        // Shared expert
        float g_buf[INTER], u_buf[INTER], dn_buf[H];
        qwen4::gemv_mt(*pool_, L.ffn_gate_shexp.type, L.ffn_gate_shexp.data, x, g_buf, INTER, H);
        qwen4::gemv_mt(*pool_, L.ffn_up_shexp.type, L.ffn_up_shexp.data, x, u_buf, INTER, H);
        for (int j = 0; j < INTER; ++j) g_buf[j] = qwen4::silu_scalar(g_buf[j]) * u_buf[j];
        qwen4::gemv_mt(*pool_, L.ffn_down_shexp.type, L.ffn_down_shexp.data, g_buf, dn_buf, H, INTER);

        float sh_gate = qwen4::sigmoid_scalar(qwen4::dot_f32(L.ffn_gate_inp_shexp.data(), x, H));
        for (int j = 0; j < H; ++j) y_out[j] += sh_gate * dn_buf[j];
        prof.moe_sh_ms += std::chrono::duration<double, std::milli>(clk::now() - t2).count();
    }

    int max_pos_ = 4096;
    std::unique_ptr<qwen4::ThreadPool> pool_;
    gguf::Header hdr1_, hdr2_;
    qwen4::MappedFile mf1_, mf2_;
    std::unordered_map<std::string, const gguf::TensorInfo*> map1_;

    bool has_ple_ = false;
    TensorView ple_table_;

    TensorView token_embd_, output_weight_, output_hc_down_, output_hc_up_;
    std::vector<float> output_hc_norm_;

    std::vector<LayerWeights> layers_;
    std::vector<LayerState> states_;
    std::vector<float> cos_t_, sin_t_;
    std::vector<int> tok_hist_;
    std::vector<float> logits_;
};

int sample_token(const std::vector<float>& logits, float temp, int top_k, float top_p, std::mt19937& rng) {
    const int V = (int)logits.size();
    if (temp <= 0.0f) {
        return (int)(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    int k = (top_k > 0 && top_k < V) ? top_k : V;
    std::vector<std::pair<float, int>> items(V);
    for (int i = 0; i < V; ++i) items[i] = {logits[i], i};
    if (k < V) {
        std::nth_element(items.begin(), items.begin() + k, items.end(),
                         [](const auto& a, const auto& b) { return a.first > b.first; });
        items.resize(k);
    }
    std::sort(items.begin(), items.end(),
              [](const auto& a, const auto& b) { return a.first > b.first; });

    float mx = items[0].first;
    std::vector<double> probs(items.size());
    double sum = 0.0;
    for (size_t i = 0; i < items.size(); ++i) {
        probs[i] = std::exp((double)(items[i].first - mx) / (double)temp);
        sum += probs[i];
    }
    for (double& p : probs) p /= sum;

    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t cut = probs.size();
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)top_p) { cut = i + 1; break; }
        }
        probs.resize(cut);
    }

    std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
    return items[dist(rng)].second;
}

std::vector<int> parse_tokens_csv(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s --model <shard1.gguf> [options]\n"
        "Options:\n"
        "  --tokens <id1,id2,...>   Comma-separated input token IDs\n"
        "  --max-tokens <N>         Tokens to generate (default: 32)\n"
        "  --max-pos <N>            Max context length (default: 4096)\n"
        "  --threads <N>            Worker threads (default: auto physical cores)\n"
        "  --temp <F>               Sampling temperature, 0 = greedy (default: 0.0)\n"
        "  --top-k <N>              Top-K filter (default: 40)\n"
        "  --top-p <F>              Top-P nucleus filter (default: 0.95)\n"
        "  --seed <N>               RNG seed (default: 42)\n"
        "  --stream-ids             Print generated token IDs one per line as they are produced\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string tokens_str;
    int max_tokens = 32;
    int max_pos = 4096;
    int threads = 0;
    float temp = 0.0f;
    int top_k = 40;
    float top_p = 0.95f;
    uint32_t seed = 42;
    std::string variant = "default";
    bool stream_ids = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need_val = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = need_val("--model");
        else if (a == "--tokens") tokens_str = need_val("--tokens");
        else if (a == "--max-tokens") max_tokens = std::atoi(need_val("--max-tokens"));
        else if (a == "--max-pos") max_pos = std::atoi(need_val("--max-pos"));
        else if (a == "--threads") threads = std::atoi(need_val("--threads"));
        else if (a == "--temp") temp = (float)std::atof(need_val("--temp"));
        else if (a == "--top-k") top_k = std::atoi(need_val("--top-k"));
        else if (a == "--top-p") top_p = (float)std::atof(need_val("--top-p"));
        else if (a == "--seed") seed = (uint32_t)std::strtoul(need_val("--seed"), nullptr, 10);
        else if (a == "--variant") variant = need_val("--variant");
        else if (a == "--stream-ids") stream_ids = true;
        else if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "Unknown arg: %s\n", a.c_str()); return 2; }
    }

    if (model_path.empty() || tokens_str.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    std::vector<int> prompt_ids = parse_tokens_csv(tokens_str);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "No prompt tokens provided.\n");
        return 2;
    }

    auto t_load0 = std::chrono::steady_clock::now();
    Qwen4Model model;
    std::string err;
    if (!model.load(model_path, max_pos, threads, err)) {
        std::fprintf(stderr, "Model load error: %s\n", err.c_str());
        return 1;
    }
    model.variant = variant;
    if (std::getenv("QWEN4_WARM_MMAP")) {
        model.warm_mmap();
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    const char* fp_name = "Scalar";
    switch (qk::quant_fast_path()) {
        case qk::FastPath::Vnni256Int: fp_name = "AVX-VNNI-256"; break;
        case qk::FastPath::Vnni512Int: fp_name = "AVX512-VNNI"; break;
        case qk::FastPath::ExactAvx2Fma: fp_name = "AVX2-FMA"; break;
        default: break;
    }

    std::fprintf(stderr, "Loaded in %.1f ms | threads=%d | kernel=%s | PLE=%s\n",
                 load_ms, model.num_threads(), fp_name, model.has_ple() ? "on" : "off");

    std::mt19937 rng(seed);
    const std::vector<float>* logits = nullptr;

    auto t_prefill0 = std::chrono::steady_clock::now();
    for (int pos = 0; pos < (int)prompt_ids.size(); ++pos) {
        logits = &model.step(prompt_ids[pos], pos);
    }
    auto t_prefill1 = std::chrono::steady_clock::now();
    double prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();

    // Warmup pass if --bench-warm is set (resets prof after prefill)
    if (std::getenv("QWEN4_RESET_PROF_DECODE")) {
        model.prof = Qwen4Model::Profile{};
    }

    std::vector<int> gen_ids;
    auto t_gen0 = std::chrono::steady_clock::now();
    for (int j = 0; j < max_tokens; ++j) {
        int nid = sample_token(*logits, temp, top_k, top_p, rng);
        gen_ids.push_back(nid);
        if (stream_ids) {
            std::printf("%d\n", nid);
            std::fflush(stdout);
        }
        if (nid == 248046 || nid == 248044) break;
        if ((int)prompt_ids.size() + j >= max_pos) break;
        logits = &model.step(nid, (int)prompt_ids.size() + j);
    }
    auto t_gen1 = std::chrono::steady_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(t_gen1 - t_gen0).count();

    if (!stream_ids) {
        std::printf("GENERATED:");
        for (size_t i = 0; i < gen_ids.size(); ++i) {
            std::printf("%s%d", (i == 0 ? " " : ","), gen_ids[i]);
        }
        std::printf("\n");
    }
    double prefill_tps = (prefill_ms > 0) ? (1000.0 * prompt_ids.size() / prefill_ms) : 0.0;
    double gen_tps = (gen_ms > 0 && !gen_ids.empty()) ? (1000.0 * gen_ids.size() / gen_ms) : 0.0;
    std::fprintf(stderr, "Prefill: %zu tok in %.1f ms (%.2f tok/s) | Decode: %zu tok in %.1f ms (%.2f tok/s)\n",
                 prompt_ids.size(), prefill_ms, prefill_tps, gen_ids.size(), gen_ms, gen_tps);
    if (model.prof.steps > 0) {
        double s = (double)model.prof.steps;
        std::fprintf(stderr, "Profile/tok (ms): emb=%.2f ple=%.2f hc=%.2f gdn=%.2f attn=%.2f moe=%.2f (rtr=%.2f exps=%.2f sh=%.2f) lm=%.2f\n",
                     model.prof.emb_ms / s, model.prof.ple_ms / s, model.prof.hc_ms / s,
                     model.prof.gdn_ms / s, model.prof.attn_ms / s, model.prof.moe_ms / s,
                     model.prof.moe_router_ms / s, model.prof.moe_exps_ms / s, model.prof.moe_sh_ms / s,
                     model.prof.lm_ms / s);
    }

    return 0;
}
