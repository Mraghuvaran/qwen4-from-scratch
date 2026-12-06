// gguf_min.hpp -- minimal from-scratch GGUF header parser (header-only, C++17).
//
// Semantics mirror ../gguf_reader.py exactly:
//   magic 'GGUF' (u32 LE 0x46554747), version u32, tensor_count u64, kv_count u64,
//   KV pairs (u64-length string key; u32 value_type; value),
//   tensor infos (string name, u32 n_dims, u64 dims[n_dims] innermost-first,
//                 u32 type, u64 offset relative to data_start),
//   data_start = align_up(position after tensor table, general.alignment or 32).
// GGUF version 1 is rejected, as in gguf_reader.py.
// Only the header is parsed; tensor payloads are never loaded here. All reads are
// bounds-checked little-endian reads, so truncated/corrupt headers fail cleanly
// instead of reading out of bounds.
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace gguf {

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> dims_ggml;  // as stored: innermost (contiguous) dim first
    std::vector<uint64_t> shape;      // reversed: PyTorch order, last dim contiguous
    uint32_t type = 0;                // GGUF tensor type id (see type_name)
    uint64_t offset = 0;              // bytes relative to Header::data_start

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : shape) n *= d;
        return n;
    }
    // GEMV view: every dim except the last (contiguous) one is flattened into rows.
    uint64_t gemv_cols() const { return shape.empty() ? 1 : shape.back(); }
    uint64_t gemv_rows() const {
        uint64_t r = 1;
        for (size_t i = 0; i + 1 < shape.size(); ++i) r *= shape[i];
        return r;
    }
};

struct Header {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    uint64_t alignment = 32;   // general.alignment if present, else 32 (gguf_reader.py)
    uint64_t data_start = 0;   // absolute file offset of tensor data region
    std::vector<TensorInfo> tensors;
    // Qwen4 PLE metadata (optional, present in main shard)
    std::vector<int64_t> ple_multipliers;
    std::vector<int64_t> ple_head_vocab_sizes;
    std::vector<int64_t> ple_head_offsets;
};

inline const char* type_name(uint32_t t) {
    // Same id->name table as gguf_reader.py TYPE_NAMES.
    switch (t) {
        case 0: return "F32";     case 1: return "F16";    case 2: return "Q4_0";
        case 3: return "Q4_1";    case 6: return "Q5_0";   case 7: return "Q5_1";
        case 8: return "Q8_0";    case 9: return "Q8_1";   case 10: return "Q2_K";
        case 11: return "Q3_K";   case 12: return "Q4_K";  case 13: return "Q5_K";
        case 14: return "Q6_K";   case 15: return "Q8_K";  case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS"; case 18: return "IQ3_XXS"; case 19: return "IQ1_S";
        case 20: return "IQ4_NL"; case 21: return "IQ3_S"; case 22: return "IQ2_S";
        case 23: return "IQ4_XS"; case 24: return "I8";    case 25: return "I16";
        case 26: return "I32";    case 27: return "I64";   case 28: return "F64";
        case 29: return "IQ1_M";  case 30: return "BF16"; case 31: return "TQ1_0";
        case 32: return "TQ2_0";  case 33: return "IQ2_M"; case 34: return "IQ3_M";
        default: return "<unknown>";
    }
}

namespace detail {

class Reader {
  public:
    Reader(const uint8_t* data, size_t size) : d_(data), n_(size) {}

    bool ok() const { return ok_; }
    const std::string& error() const { return err_; }
    size_t pos() const { return p_; }
    bool fail(const char* msg) {
        if (ok_) { ok_ = false; err_ = msg; }
        return false;
    }

    bool need(size_t k) {
        if (p_ + k < p_ || p_ + k > n_) return fail("truncated GGUF header");
        return true;
    }
    uint8_t u8() {
        if (!need(1)) return 0;
        return d_[p_++];
    }
    uint16_t u16() {
        if (!need(2)) return 0;
        uint16_t v = (uint16_t)(d_[p_] | ((uint16_t)d_[p_ + 1] << 8));
        p_ += 2;
        return v;
    }
    uint32_t u32() {
        if (!need(4)) return 0;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) v |= (uint32_t)d_[p_ + i] << (8 * i);
        p_ += 4;
        return v;
    }
    uint64_t u64() {
        if (!need(8)) return 0;
        uint64_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint64_t)d_[p_ + i] << (8 * i);
        p_ += 8;
        return v;
    }
    bool skip(size_t k) {
        if (!need(k)) return false;
        p_ += k;
        return true;
    }
    // GGUF string: u64 byte length + bytes (not NUL-terminated).
    std::string str() {
        uint64_t len = u64();
        if (!ok_) return std::string();
        if (len > (uint64_t)(n_ - p_)) { fail("GGUF string length exceeds header"); return std::string(); }
        std::string s(reinterpret_cast<const char*>(d_ + p_), (size_t)len);
        p_ += (size_t)len;
        return s;
    }

    // Skip one metadata value of GGUF type t (0..12), gguf_reader.py value types:
    // 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32, 7 bool, 8 string,
    // 9 array (u32 elem type + u64 len), 10 u64, 11 i64, 12 f64.
    bool skip_value(uint32_t t, int depth) {
        if (depth > 16) return fail("GGUF metadata array nesting too deep");
        switch (t) {
            case 0: case 1: case 7: return skip(1);
            case 2: case 3: return skip(2);
            case 4: case 5: case 6: return skip(4);
            case 10: case 11: case 12: return skip(8);
            case 8: { (void)str(); return ok_; }
            case 9: {
                uint32_t et = u32();
                uint64_t len = u64();
                if (!ok_) return false;
                for (uint64_t i = 0; i < len; ++i)
                    if (!skip_value(et, depth + 1)) return false;
                return true;
            }
            default: return fail("unknown GGUF metadata value type");
        }
    }

    // Read an integer metadata value (used only for general.alignment).
    bool read_int_value(uint32_t t, uint64_t& out) {
        switch (t) {
            case 0: case 7: out = u8(); return ok_;
            case 1: out = (uint64_t)(int64_t)(int8_t)u8(); return ok_;
            case 2: out = u16(); return ok_;
            case 3: out = (uint64_t)(int64_t)(int16_t)u16(); return ok_;
            case 4: out = u32(); return ok_;
            case 5: out = (uint64_t)(int64_t)(int32_t)u32(); return ok_;
            case 10: out = u64(); return ok_;
            case 11: out = u64(); return ok_;
            default: return fail("general.alignment is not an integer value");
        }
    }

    bool read_int_array(uint32_t t, std::vector<int64_t>& out) {
        if (t != 9) return fail("expected array metadata value");
        uint32_t et = u32();
        uint64_t len = u64();
        if (!ok_) return false;
        if (len > 1048576u) return fail("GGUF int array implausible");
        out.resize((size_t)len);
        for (uint64_t i = 0; i < len; ++i) {
            uint64_t v = 0;
            if (!read_int_value(et, v)) return false;
            out[(size_t)i] = (int64_t)v;
        }
        return true;
    }

  private:
    const uint8_t* d_;
    size_t n_;
    size_t p_ = 0;
    bool ok_ = true;
    std::string err_;
};

}  // namespace detail

// Parse a GGUF header from the first `size` bytes of a file. Returns false and
// sets `err` on any malformed/truncated input. The buffer is not retained.
inline bool parse_header(const uint8_t* data, size_t size, Header& out, std::string& err) {
    detail::Reader r(data, size);
    out = Header();

    uint32_t magic = r.u32();
    if (!r.ok()) { err = r.error(); return false; }
    if (magic != 0x46554747u) {  // 'GGUF' little-endian, as in gguf_reader.py
        err = "bad magic (not GGUF)";
        return false;
    }
    out.version = r.u32();
    if (out.version == 1) { err = "GGUF v1 not supported by this reader"; return false; }
    out.tensor_count = r.u64();
    out.kv_count = r.u64();
    if (!r.ok()) { err = r.error(); return false; }

    for (uint64_t i = 0; i < out.kv_count; ++i) {
        std::string key = r.str();
        uint32_t vt = r.u32();
        if (!r.ok()) { err = r.error(); return false; }
        if (key == "general.alignment") {
            uint64_t v = 32;
            if (!r.read_int_value(vt, v)) { err = r.error(); return false; }
            out.alignment = v;
        } else if (key == "qwen4exp.ple.layer_multipliers") {
            if (!r.read_int_array(vt, out.ple_multipliers)) { err = r.error(); return false; }
        } else if (key == "qwen4exp.ple.head_vocab_sizes") {
            if (!r.read_int_array(vt, out.ple_head_vocab_sizes)) { err = r.error(); return false; }
        } else if (key == "qwen4exp.ple.head_offsets") {
            if (!r.read_int_array(vt, out.ple_head_offsets)) { err = r.error(); return false; }
        } else if (!r.skip_value(vt, 0)) {
            err = r.error();
            return false;
        }
    }

    // Cap the reserve: a corrupt header can claim an astronomical tensor_count
    // before any tensor bytes are read; the loop below fails fast on truncation.
    out.tensors.reserve((size_t)(out.tensor_count < 1048576u ? out.tensor_count : 1048576u));
    for (uint64_t i = 0; i < out.tensor_count; ++i) {
        TensorInfo t;
        t.name = r.str();
        uint32_t nd = r.u32();
        if (!r.ok()) { err = r.error(); return false; }
        if (nd > 64) { err = "GGUF tensor ndims implausible"; return false; }
        t.dims_ggml.resize(nd);
        for (uint32_t k = 0; k < nd; ++k) t.dims_ggml[k] = r.u64();
        t.type = r.u32();
        t.offset = r.u64();
        if (!r.ok()) { err = r.error(); return false; }
        // Overflow-checked numel, then store PyTorch-order shape (reversed dims).
        uint64_t numel = 1;
        for (uint64_t d : t.dims_ggml) {
            if (d != 0 && numel > UINT64_MAX / d) { err = "GGUF tensor numel overflow"; return false; }
            numel *= d;
        }
        t.shape.assign(t.dims_ggml.rbegin(), t.dims_ggml.rend());
        out.tensors.push_back(t);
    }

    if (out.alignment == 0) out.alignment = 32;  // guard: python would divide by zero
    uint64_t p = r.pos();
    out.data_start = (p + out.alignment - 1) / out.alignment * out.alignment;
    return true;
}

// Read at most `max_bytes` from the front of `path` and parse the header there.
// Mirrors gguf_reader.inventory(read_bytes=64MiB): the 23.7GB shard is never loaded.
inline bool read_header_file(const std::string& path, Header& out, std::string& err,
                             size_t max_bytes = 64u * 1024u * 1024u) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "cannot open file: " + path; return false; }
    std::vector<uint8_t> buf(max_bytes);
    f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)buf.size());
    size_t n = (size_t)f.gcount();
    if (n == 0) { err = "empty or unreadable file: " + path; return false; }
    buf.resize(n);
    return parse_header(buf.data(), buf.size(), out, err);
}

inline const TensorInfo* find_tensor(const Header& h, const char* name) {
    for (const TensorInfo& t : h.tensors)
        if (t.name == name) return &t;
    return nullptr;
}

inline uint64_t tensor_file_offset(const Header& h, const TensorInfo& t) {
    return h.data_start + t.offset;
}

}  // namespace gguf
