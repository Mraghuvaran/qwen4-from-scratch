"""From-scratch GGUF reader (parser + dequantizers), no gguf-py / llama.cpp.

GGUF layout: magic 'GGUF', version u32, tensor_count u64, kv_count u64,
KV pairs (string key; u32 value_type; value), tensor infos
(name, n_dims u32, dims u64[n] (innermost first), type u32, offset u64),
then tensor data at alignment (metadata general.alignment, default 32).
Value types: 0 u8,1 i8,2 u16,3 i16,4 u32,5 i32,6 f32,7 bool,8 string,
9 array (u32 elem type + u64 len),10 u64,11 i64,12 f64.
"""
import struct

TYPE_NAMES = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",9:"Q8_1",
              10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",15:"Q8_K",16:"IQ2_XXS",
              17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",
              23:"IQ4_XS",24:"I8",25:"I16",26:"I32",27:"I64",28:"F64",29:"IQ1_M",
              30:"BF16",31:"TQ1_0",32:"TQ2_0",33:"IQ2_M",34:"IQ3_M"}
# (elements per block, bytes per block)
BLOCK = {0:(1,4),1:(1,2),30:(1,2),2:(32,18),3:(32,20),6:(32,22),7:(24+8,24),8:(32,34),
         9:(32,36),10:(256,84),11:(256,110),12:(256,144),13:(256,176),14:(256,210),
         15:(256,292),23:(256,136),20:(32,18)}
IQ4_NL_KVALUES = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

class _R:
    def __init__(self, data): self.d=data; self.p=0
    def u(self, fmt):
        s = struct.calcsize(fmt); v = struct.unpack_from(fmt, self.d, self.p); self.p += s
        return v[0] if len(v)==1 else v
    def string(self):
        n = self.u("<Q"); s = self.d[self.p:self.p+n]; self.p += n
        return s.decode("utf-8", "replace")
    def value(self, t=None):
        if t is None: t = self.u("<I")
        if t==0 or t==7: return self.u("<B")
        if t==1: return self.u("<b")
        if t==2: return self.u("<H")
        if t==3: return self.u("<h")
        if t==4: return self.u("<I")
        if t==5: return self.u("<i")
        if t==6: return self.u("<f")
        if t==8: return self.string()
        if t==9:
            et = self.u("<I"); n = self.u("<Q")
            return [self.value(et) for _ in range(n)]
        if t==10: return self.u("<Q")
        if t==11: return self.u("<q")
        if t==12: return self.u("<d")
        raise ValueError(f"unknown gguf value type {t}")

def parse_header(data):
    """data: bytes containing at least the header. Returns (metadata, tensors, data_start)."""
    r = _R(data)
    magic = r.u("<I")
    if magic != 0x46554747: raise ValueError(f"bad magic {magic:#x} (not GGUF)")
    version = r.u("<I")
    if version == 1: raise ValueError("GGUF v1 not supported by this reader")
    n_tensors = r.u("<Q"); n_kv = r.u("<Q")
    meta = {}
    for _ in range(n_kv):
        k = r.string(); meta[k] = r.value()
    tensors = []
    for _ in range(n_tensors):
        name = r.string(); nd = r.u("<I")
        dims = [r.u("<Q") for _ in range(nd)]  # innermost-first (ggml order)
        typ = r.u("<I"); off = r.u("<Q")
        tensors.append({"name": name, "shape": list(reversed(dims)), "type": typ,
                        "type_name": TYPE_NAMES.get(typ, str(typ)), "offset": off})
    align = int(meta.get("general.alignment", 32))
    data_start = (r.p + align - 1)//align*align
    return meta, tensors, data_start

def _dequant_raw(raw, typ, numel):
    import numpy as np
    if typ == 0: return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    if typ == 1: return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if typ == 30: return (np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
    if typ == 8:  # Q8_0: block = f16 d + i8[32]
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
        d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
        q = b[:, 2:].copy().view(np.int8).astype(np.float32)
        return (q * d[:, None]).reshape(-1)[:numel]
    if typ in (2, 3):  # Q4_0 (d, qs[16]) / Q4_1 (d, m, qs[16]); low nibbles = first 16 values
        bs = 18 if typ == 2 else 20
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bs)
        if typ == 2:
            d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32); m = np.zeros_like(d); qs = b[:, 2:]
        else:
            d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
            m = b[:, 2:4].copy().view("<f2")[:, 0].astype(np.float32); qs = b[:, 4:]
        lo = (qs & 0x0F).astype(np.float32); hi = (qs >> 4).astype(np.float32)
        q = np.concatenate([lo, hi], axis=1)
        v = (q + m[:, None]) * d[:, None] if typ == 3 else (q - 8.0) * d[:, None]
        return v.reshape(-1)[:numel]
    if typ == 6:  # Q5_0: f16 d, qh u32 (32 high bits), qs[16]
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 22); n = b.shape[0]
        d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
        bits = ((b[:, 2:6].copy().view("<u4")[:, 0][:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & 1).astype(np.uint8)
        ql = (b[:, 6:].reshape(n, -1, 1, 16) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)
        q = (ql.reshape(n, -1) | (bits << np.uint8(4))).astype(np.int8) - np.int8(16)
        return (d[:, None] * q.astype(np.float32)).reshape(-1)[:numel]
    if typ in (12, 13):  # Q4_K (144B) / Q5_K (176B): superblocks of 256, 8 subblocks of 32
        bs = 144 if typ == 12 else 176
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bs); n = b.shape[0]
        d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
        dmin = b[:, 2:4].copy().view("<f2")[:, 0].astype(np.float32)
        sc_, mn_ = _k_scale_min(b[:, 4:16])
        dd = (d[:, None] * sc_).reshape(n, 8, 1); dm = (dmin[:, None] * mn_).reshape(n, 8, 1)
        if typ == 12:
            qs = b[:, 16:]
            q = ((qs.reshape(n, -1, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, -1, 32).astype(np.float32)
        else:
            qh = b[:, 16:48]; qs = b[:, 48:]
            ql = ((qs.reshape(n, -1, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, -1, 32)
            qh = ((qh.reshape(n, -1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)) & np.uint8(0x01)).reshape(n, -1, 32)
            q = (ql | (qh << np.uint8(4))).astype(np.float32)
        return (dd * q - dm).reshape(-1)[:numel]
    if typ == 14:  # Q6_K: ql[128], qh[64], scales i8[16], f16 d ; 16 subblocks of 16
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 210); n = b.shape[0]
        ql = ((b[:, :128].reshape(n, -1, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, -1, 32)
        qh = ((b[:, 128:192].reshape(n, -1, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(0x03)).reshape(n, -1, 32)
        q = (ql | (qh << np.uint8(4))).astype(np.int8) - np.int8(32)
        q = q.reshape(n, 16, -1).astype(np.float32)
        scales = b[:, 192:208].copy().view(np.int8).astype(np.float32)
        d = b[:, 208:210].copy().view("<f2")[:, 0].astype(np.float32)
        dd = (d[:, None] * scales).reshape(n, 16, 1)
        return (dd * q).reshape(-1)[:numel]
    if typ == 10:  # Q2_K: scales[16] (lo/hi nibbles), qs[64], f16 d, f16 dmin
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 84); n = b.shape[0]
        scales = b[:, :16]
        d = b[:, 80:82].copy().view("<f2")[:, 0].astype(np.float32)
        dmin = b[:, 82:84].copy().view("<f2")[:, 0].astype(np.float32)
        dl = (d[:, None] * (scales & 0xF).astype(np.float32)).reshape(n, 16, 1)
        ml = (dmin[:, None] * (scales >> 4).astype(np.float32)).reshape(n, 16, 1)
        q = ((b[:, 16:80].reshape(n, -1, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)) & np.uint8(3)).reshape(n, 16, 16).astype(np.float32)
        return (dl * q - ml).reshape(-1)[:numel]
    if typ == 11:  # Q3_K: hmask[32], qs[64], scales[12], f16 d
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 110); n = b.shape[0]
        # layout: hmask(32) qs(64) scales(12) d(2) = 110 bytes
        d = b[:, 108:110].copy().view("<f2")[:, 0].astype(np.float32)
        ls = (b[:, 96:104].reshape(n, 1, 8) >> np.array([0, 4], dtype=np.uint8).reshape(1, 2, 1)).reshape(n, 16)
        hs = (b[:, 104:108].reshape(n, 1, 4) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 4, 1)).reshape(n, 16)
        scales = (((ls & np.uint8(0x0F)) | ((hs & np.uint8(0x03)) << np.uint8(4))).astype(np.int8) - np.int8(32)).astype(np.float32)
        dl = (d[:, None] * scales).reshape(n, 16, 1)
        ql = ((b[:, 32:96].reshape(n, -1, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)).reshape(n, 16, 16)) & np.uint8(3)
        qh = ((b[:, :32].reshape(n, -1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)).reshape(n, 16, 16) & np.uint8(1)) ^ np.uint8(1)
        q = (ql.astype(np.int8) - (qh << np.uint8(2)).astype(np.int8)).astype(np.float32)
        return (dl * q).reshape(-1)[:numel]
    if typ == 20:  # IQ4_NL: f16 d + 16 nibble bytes per 32 elems -> NL codebook
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18); n = b.shape[0]
        d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
        qidx = ((b[:, 2:].reshape(n, -1, 1, 16) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)).reshape(n, -1)
        kv = np.array(IQ4_NL_KVALUES, dtype=np.int8)
        return (d[:, None] * kv[qidx].astype(np.float32)).reshape(-1)[:numel]
    if typ == 23:  # IQ4_XS: f16 d, u16 scales_h, scales_l[4], qs[128] nibbles -> IQ4_NL codebook
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 136); n = b.shape[0]
        d = b[:, :2].copy().view("<f2")[:, 0].astype(np.float32)
        sh = ((b[:, 2:4].copy().view("<u2")[:, 0].reshape(n, 1, 1)
               >> (2 * np.arange(8, dtype=np.uint16)).reshape(1, -1, 1)) & np.uint16(0x03)).reshape(n, 8).astype(np.uint8)
        sl = ((b[:, 4:8].reshape(n, -1, 1) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2)) & np.uint8(0x0F)).reshape(n, 8)
        scales = ((sl | (sh << np.uint8(4))).astype(np.int8) - np.int8(32)).astype(np.float32)
        dl = (d[:, None] * scales).reshape(n, 8, 1)
        qidx = ((b[:, 8:].reshape(n, -1, 1, 16) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1))
                .reshape(n, -1, 32, 1) & np.uint8(0x0F))
        kv = np.array(IQ4_NL_KVALUES, dtype=np.int8)
        q = kv[qidx].astype(np.float32).reshape(n, 8, 32)
        return (dl * q).reshape(-1)[:numel]
    raise NotImplementedError(f"dequant for type {TYPE_NAMES.get(typ,typ)} not implemented yet")

def _k_scale_min(scales):
    """Unpack Q4_K/Q5_K 12-byte packed 6-bit subblock scales/mins -> (sc,mn) [n,8]."""
    import numpy as np
    n = scales.shape[0]
    s = scales.reshape(n, 3, 4)
    A, B, C = s[:, 0, :], s[:, 1, :], s[:, 2, :]
    sc = np.concatenate([A & 0x3F, (C & 0x0F) | ((A >> 2) & 0x30)], axis=-1).astype(np.float32)
    mn = np.concatenate([B & 0x3F, (C >> 4) | ((B >> 2) & 0x30)], axis=-1).astype(np.float32)
    return sc, mn

def read_tensor(path, tensor, data_start):
    import numpy as np
    numel = 1
    for s in tensor["shape"]: numel *= s
    if tensor["type"] in BLOCK:
        epb, bpb = BLOCK[tensor["type"]]
    else:
        raise NotImplementedError(f"unknown block for {tensor['type_name']}")
    nblocks = (numel + epb - 1)//epb
    start = data_start + tensor["offset"]
    with open(path, "rb") as f:
        f.seek(start); raw = f.read(nblocks * bpb)
    arr = _dequant_raw(raw, tensor["type"], numel)
    return arr.reshape(tensor["shape"])

def read_rows(path, tensor, data_start, r0, r1):
    """Dequantize only rows [r0, r1) of the outermost dimension (e.g. selected
    experts from a stacked expert tensor). Blocks run along the last dim."""
    import numpy as np
    shape = tensor["shape"]; numel = 1
    for s in shape: numel *= s
    epb, bpb = BLOCK[tensor["type"]]
    row_elems = numel // shape[0]
    assert row_elems % epb == 0, (tensor["name"], shape, epb)
    bytes_per_row = row_elems // epb * bpb
    start = data_start + tensor["offset"] + r0 * bytes_per_row
    nbytes = (r1 - r0) * bytes_per_row
    with open(path, "rb") as f:
        f.seek(start); raw = f.read(nbytes)
    arr = _dequant_raw(raw, tensor["type"], (r1 - r0) * row_elems)
    return arr.reshape([r1 - r0] + list(shape[1:]))

def inventory(path, read_bytes=64*1024*1024):
    with open(path, "rb") as f: data = f.read(read_bytes)
    meta, tensors, ds = parse_header(data)
    return meta, tensors, ds

if __name__ == "__main__":
    import sys, collections, glob, os
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if not path:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant-q4k")
        cands = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                 if os.path.isfile(p) and os.path.getsize(p) > 1_000_000]
        path = max(cands, key=os.path.getsize) if cands else None
    print("file:", path)
    meta, tensors, ds = inventory(path)
    print(f"data_start={ds} tensors={len(tensors)}")
    print("== metadata (arch-relevant) ==")
    for k in sorted(meta):
        if any(s in k for s in ("architecture","block_count","context_length","embedding_length","feed_forward","attention.head_count","expert","general.name","general.file_type","quantization_version","rope","tokenizer.ggml.model","vocab_size")):
            print(f"  {k} = {meta[k]!r}")
    print("== tensor types ==", collections.Counter(t["type_name"] for t in tensors))
    print("== first/last tensor names ==")
    for t in tensors[:12]: print(" ", t["name"], t["shape"], t["type_name"])
    print("  ...")
    for t in tensors[-6:]: print(" ", t["name"], t["shape"], t["type_name"])
    json_out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gguf-inventory.json")
    import json; json.dump({"meta": {k: str(v) for k, v in meta.items()}, "tensors": tensors, "data_start": ds}, open(json_out, "w"), indent=1)
    print("wrote", json_out)
