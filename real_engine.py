"""Real-weights Qwen4-35B-A3B text decode, from scratch in NumPy.

Implements the exact semantics of transformers qwen4_moe (read as reference):
hyper-connection streams (GatedResidual), Gated-DeltaNet linear layers,
GQA full attention with Q+gate fused q_proj, QSA indexer (mean-pooled
compression groups of 4, ReLU-score top-512 groups + tail), MoE
softmax/top8/renorm + sigmoid-gated shared expert, final HC mixer, lm_head.

Documented divergences for this v1:
- PLE (blk.1 per-layer embedding) is SKIPPED: its giant n-gram table tensor
  lives in GGUF shard 2, which was not downloaded. Output will differ from
  the reference wherever PLE contributes (layer 1 input).
- MTP block (blk.40) is not used for the main forward pass.
- Dense tensors are dequantized once and cached (f32, ~7GB); experts are
  dequantized per use (top-8) with an LRU cache. This is a correctness
  engine, not the fast path (that is cshelper + GGUF->int8 export, next).
"""
import json, os, sys, time
from collections import OrderedDict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import inventory, read_tensor, read_rows

HERE = os.path.dirname(os.path.abspath(__file__))
GGUF_PATH = os.path.join(HERE, "quant-q4k", "UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
CFG_PATH = os.path.join(HERE, "model-config", "config.json")

def silu(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return x / (1.0 + np.exp(-x))

def sigmoid(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1.0 / (1.0 + np.exp(-x))

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def rms_norm(x, w, eps=1e-6, group=None):
    """Qwen4MoeTextRMSNorm. NOTE: GGUF conversion folds the transformers
    (1+w) parameterization into the stored weight (values are ~1-centered,
    verified in stats_norms.py), so the multiplier here is w directly."""
    xf = x.astype(np.float32, copy=False)
    if group:
        shp = xf.shape; xg = xf.reshape(shp[:-1] + (-1, group))
        out = xg * (np.mean(xg ** 2, axis=-1, keepdims=True) + eps) ** -0.5
        out = out.reshape(shp)
    else:
        out = xf * (np.mean(xf ** 2, axis=-1, keepdims=True) + eps) ** -0.5
    return out * w.astype(np.float32, copy=False)

def rms_plain(x, w, eps=1e-6):
    """RMSNormGated norm part: plain multiplier w (init ones)."""
    xf = x.astype(np.float32, copy=False)
    return xf * (np.mean(xf ** 2, axis=-1, keepdims=True) + eps) ** -0.5 * w.astype(np.float32, copy=False)

def l2norm(x, eps=1e-6):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)

class RealModel:
    def __init__(self, max_pos=16384, expert_cache=512):
        cfg = json.load(open(CFG_PATH, encoding="utf-8"))["text_config"]
        self.cfg = cfg
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.H = int(cfg["hidden_size"]); self.HC = int(cfg["hc_count"])
        self.layer_types = cfg["layer_types"]; self.nlayers = len(self.layer_types)
        self.heads = int(cfg["num_attention_heads"]); self.kvheads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"]); self.rot_dim = int(self.head_dim * cfg.get("partial_rotary_factor", 0.25))
        self.topk = int(cfg["num_experts_per_tok"]); self.experts_n = int(cfg["num_experts"])
        self.inter = int(cfg["moe_intermediate_size"])
        self.max_pos = max_pos
        theta = float(cfg["rope_parameters"]["rope_theta"])
        inv_freq = theta ** (-np.arange(0, self.rot_dim, 2, dtype=np.float64) / self.rot_dim)
        ang = np.outer(np.arange(max_pos), inv_freq).astype(np.float32)
        self.cos_t = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1)
        self.sin_t = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1)
        self.meta, tensors, self.ds = inventory(GGUF_PATH, read_bytes=64 * 1024 * 1024)
        self.byname = {t["name"]: t for t in tensors}
        self.path = GGUF_PATH
        self.shard2 = GGUF_PATH.replace("00001", "00002")
        self.byname2 = {}; self.ds2 = None; self.ple_table = None
        if os.path.exists(self.shard2):
            _m2, t2, self.ds2 = inventory(self.shard2, read_bytes=64 * 1024 * 1024)
            self.byname2 = {t["name"]: t for t in t2}
            self.ple_table = next((k for k in self.byname2 if "per_layer" in k), None)
            print(f"shard2 loaded: {len(t2)} tensors, ple_table={self.ple_table}", flush=True)
        self.ple_mults = [int(x) for x in self.meta.get("qwen4exp.ple.layer_multipliers", [])]
        self.ple_primes = [int(x) for x in self.meta.get("qwen4exp.ple.head_vocab_sizes", [])]
        self.ple_offsets = [int(x) for x in self.meta.get("qwen4exp.ple.head_offsets", [])]
        self._dense = {}
        self._exp_cache = OrderedDict(); self._exp_cap = expert_cache
        self._lm = None; self._final_mixer = None
        self.reset()
        print(f"RealModel: {len(tensors)} tensors, {self.nlayers} layers, data_start={self.ds}", flush=True)

    def reset(self):
        self.state = []
        self._tok_hist = []
        for li, lt in enumerate(self.layer_types):
            if lt == "linear_attention":
                self.state.append({"S": np.zeros((32, 128, 128), dtype=np.float32),
                                   "conv_hist": np.zeros((3, 8192), dtype=np.float32)})
            else:
                self.state.append({"K": np.zeros((2, self.max_pos, 256), dtype=np.float32),
                                   "V": np.zeros((2, self.max_pos, 256), dtype=np.float32),
                                   "idx_raw": [], "compK": []})
            if li == 1:
                self.state[li]["ple_conv_hist"] = np.zeros((9, 8192), dtype=np.float32)

    def _T(self, name): return self.byname[f"blk.{''}{name}"] if False else self.byname[name]

    def _read(self, name): return read_tensor(self.path, self.byname[name], self.ds)

    def _dense_layer(self, li):
        if li in self._dense: return self._dense[li]
        p = f"blk.{li}."
        names = ["ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight",
                 "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight",
                 "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight",
                 "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"]
        if li == 1:
            names += ["ple_key.weight", "ple_value.weight", "ple_conv1d.weight",
                      "ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"]
        if self.layer_types[li] == "linear_attention":
            names += ["attn_qkv_gate.weight", "ssm_beta_alpha.weight", "ssm_conv1d.weight",
                      "ssm_a", "ssm_dt.bias", "ssm_norm.weight", "ssm_out.weight"]
        else:
            names += ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                      "attn_q_norm.weight", "attn_k_norm.weight",
                      "indexer.q_proj.weight", "indexer.k_proj.weight",
                      "indexer.q_norm.weight", "indexer.k_norm.weight"]
        d = {n[:-7] if n.endswith(".weight") else n: self._read(p + n) for n in names}
        self._dense[li] = d
        return d

    def _expert(self, li, e):
        key = (li, e)
        if key in self._exp_cache:
            v = self._exp_cache.pop(key); self._exp_cache[key] = v; return v
        p = f"blk.{li}."
        g = read_rows(self.path, self.byname[p + "ffn_gate_exps.weight"], self.ds, e, e + 1)[0]
        u = read_rows(self.path, self.byname[p + "ffn_up_exps.weight"], self.ds, e, e + 1)[0]
        dn = read_rows(self.path, self.byname[p + "ffn_down_exps.weight"], self.ds, e, e + 1)[0]
        v = (g, u, dn); self._exp_cache[key] = v
        while len(self._exp_cache) > self._exp_cap: self._exp_cache.popitem(last=False)
        return v

    def _lm_head(self):
        if self._lm is None:
            t0 = time.time(); self._lm = self._read("output.weight")
            print(f"lm_head dequantized {self._lm.shape} in {time.time()-t0:.1f}s", flush=True)
        return self._lm

    def _rope(self, x, pos):
        cos, sin = self.cos_t[pos], self.sin_t[pos]
        y = x.copy()
        if not getattr(self, "variant", {}).get("rope_half"):
            xr = x[..., :self.rot_dim].reshape(x.shape[:-1] + (-1, 2))
            x0, x1 = xr[..., 0].copy(), xr[..., 1].copy()
            c32, s32 = cos[:self.rot_dim // 2], sin[:self.rot_dim // 2]
            xr[..., 0] = x0 * c32 - x1 * s32; xr[..., 1] = x1 * c32 + x0 * s32
            y[..., :self.rot_dim] = xr.reshape(x.shape[:-1] + (self.rot_dim,))
            return y
        xr = x[..., :self.rot_dim]
        x1, x2 = xr[..., :self.rot_dim // 2], xr[..., self.rot_dim // 2:]
        rot = np.concatenate([-x2, x1], axis=-1)
        y[..., :self.rot_dim] = xr * cos + rot * sin
        return y

    def _gated_residual(self, hyper, P, which, final=False):
        if final:
            w = self._read("output_hc_norm.weight"); dinj = self._read("output_hc_down.weight"); up = self._read("output_hc_up.weight")
        else:
            w = P[f"hc_{which}_norm"]; dinj = P[f"hc_{which}_down_inject"]; up = P[f"hc_{which}_up"]
        normed = rms_norm(hyper, w, self.eps, group=self.H)
        mixed = None
        variant = getattr(self, "variant", {})
        if variant.get("hc_inj_first") and not final:
            down_rows, inj_rows = dinj[4:260], dinj[:4]
        else:
            down_rows, inj_rows = dinj[:256], dinj[256:260]
        down = silu((down_rows @ normed) / self.HC)
        mixw = sigmoid(up @ down).reshape(self.HC, self.H)
        mixed = (mixw * normed.reshape(self.HC, self.H)).mean(axis=0)
        if final: return mixed
        inj = 2.0 * sigmoid((inj_rows @ normed) / self.HC)
        return mixed, inj

    def _ple(self, hyper, li, st):
        """Per-layer embedding injection at blk.1 (n-gram hash -> gated value
        + dilated depthwise conv). Returns [8192] added to hyper input."""
        if self.ple_table is None or not self.ple_mults or len(self.ple_primes) < 16 or getattr(self, "variant", {}).get("ple_off"):
            return np.zeros_like(hyper)
        P = self._dense_layer(li)
        hist = self._tok_hist
        seg_start = 0
        for i, t in enumerate(hist):
            if t == 248044: seg_start = i + 1
        def shifted(s):
            idx = len(hist) - 1 - s
            return hist[idx] if idx >= seg_start else 248044
        s0, s1, s2 = shifted(0), shifted(1), shifted(2)
        mults = self.ple_mults[::-1] if getattr(self, "variant", {}).get("ple_mult_rev") else self.ple_mults
        MASK = (1 << 64) - 1
        u2 = ((s0 * mults[0]) & MASK) ^ ((s1 * mults[1]) & MASK)
        u3 = u2 ^ ((s2 * mults[2]) & MASK)
        def s64(u): return u - (1 << 64) if u >= (1 << 63) else u
        ids = [s64(u2) % self.ple_primes[h] + self.ple_offsets[h] for h in range(8)]
        ids += [s64(u3) % self.ple_primes[h] + self.ple_offsets[h] for h in range(8, 16)]
        tt = self.byname2[self.ple_table]
        emb = np.concatenate([read_rows(self.shard2, tt, self.ds2, i, i + 1)[0] for i in ids])
        if getattr(self, "debug_ple", False):
            print(f"  PLE pos-hist={hist[-3:]} ids0={ids[:3]} emb_norm={np.linalg.norm(emb):.3f} emb_std={emb.std():.4f}", flush=True)
        key = rms_norm(P["ple_key"] @ emb, P["ple_norm_key"], self.eps, group=self.H).reshape(4, self.H)
        value = P["ple_value"] @ emb
        query = rms_norm(hyper, P["ple_norm_query"], self.eps, group=self.H).reshape(4, self.H)
        g = (key * query).sum(axis=1) / np.sqrt(self.H)
        gate = np.sign(g) * np.sqrt(np.maximum(np.abs(g), 1e-6))
        gated = (sigmoid(gate)[:, None] * value[None, :]).reshape(-1)
        gated_normed = rms_norm(gated, P["ple_norm_conv"], self.eps, group=self.H)
        hist9 = st["ple_conv_hist"]; w = P["ple_conv1d"]
        if getattr(self, "variant", {}).get("ple_conv_rev"):
            conv_out = w[:, 3] * gated_normed + w[:, 2] * hist9[2] + w[:, 1] * hist9[5] + w[:, 0] * hist9[8]
        else:
            conv_out = w[:, 0] * gated_normed + w[:, 1] * hist9[2] + w[:, 2] * hist9[5] + w[:, 3] * hist9[8]
        for i in range(8, 0, -1): hist9[i] = hist9[i - 1]
        hist9[0] = gated_normed
        if getattr(self, "debug_ple", False):
            print(f"  PLE gate={np.round(gate, 3)} value_norm={np.linalg.norm(value):.2f} gated_norm={np.linalg.norm(gated):.2f} conv_norm={np.linalg.norm(conv_out):.2f} out_norm={np.linalg.norm(gated + silu(conv_out)):.2f} hyper_norm={np.linalg.norm(hyper):.2f}", flush=True)
        return gated + silu(conv_out)

    def _gdn(self, x, li, st):
        P = self._dense[li]
        qkvz = P["attn_qkv_gate"] @ x
        variant = getattr(self, "variant", {})
        if variant.get("z_first"):
            z = qkvz[:4096]; u = qkvz[4096:]
        else:
            u = qkvz[:8192]; z = qkvz[8192:]
        hist = st["conv_hist"]  # rows: prev1, prev2, prev3 (pre-conv u)
        conv = P["ssm_conv1d"]  # [8192,4]; PyTorch Conv1d: out[t]=sum_k W[:,k]*u[t+k-3]
        if variant.get("conv_direct"):
            cu = conv[:, 0] * u + conv[:, 1] * hist[0] + conv[:, 2] * hist[1] + conv[:, 3] * hist[2]
        else:  # PyTorch Conv1d lag order (w[3]=current); validated vs ggml order in sweeps
            cu = conv[:, 3] * u + conv[:, 2] * hist[0] + conv[:, 1] * hist[1] + conv[:, 0] * hist[2]
        hist[2] = hist[1]; hist[1] = hist[0]; hist[0] = u
        qkv = silu(cu)
        if variant.get("gdn_qvk"):
            q = qkv[:2048].reshape(16, 128); v = qkv[2048:6144].reshape(32, 128); k = qkv[6144:].reshape(16, 128)
        elif variant.get("gdn_qkv_interleave"):
            chunks = qkv.reshape(16, 512)
            q = chunks[:, :128].copy(); k = chunks[:, 128:256].copy(); v = chunks[:, 256:].reshape(32, 128).copy()
        else:
            q = qkv[:2048].reshape(16, 128); k = qkv[2048:4096].reshape(16, 128); v = qkv[4096:].reshape(32, 128)
        ba = P["ssm_beta_alpha"] @ x
        if variant.get("ba_interleave"):
            beta = sigmoid(ba[0::2]); a = ba[1::2]
        elif variant.get("ba_interleave_swap"):
            beta = sigmoid(ba[1::2]); a = ba[0::2]
        elif variant.get("swap_ba"):
            beta = sigmoid(ba[32:]); a = ba[:32]
        else:  # GGUF layout [beta(32); alpha(32)] blocks (llama.cpp graph authoritative)
            beta = sigmoid(ba[:32]); a = ba[32:]
        if variant.get("a_log_raw"):
            g = -np.exp(P["ssm_a"]) * np.logaddexp(0.0, a + P["ssm_dt.bias"])
        else:  # GGUF converter pre-folded -exp(A_log) into ssm_a (all values < 0, verified)
            g = P["ssm_a"] * np.logaddexp(0.0, a + P["ssm_dt.bias"])
        q = l2norm(q) / np.sqrt(128.0); k = l2norm(k)
        qr = np.tile(q, (2, 1)); kr = np.tile(k, (2, 1))
        S = st["S"]
        S *= np.exp(g)[:, None, None]
        pred = np.einsum("hd,hdv->hv", kr, S)
        delta = (v - pred) * beta[:, None]
        S += kr[:, :, None] * delta[:, None, :]
        out = np.einsum("hd,hdv->hv", qr, S)
        out = rms_plain(out, P["ssm_norm"]) * sigmoid(z.reshape(32, 128))
        return out.reshape(-1) @ P["ssm_out"].T

    def _full_attn(self, x, pos, li, st):
        P = self._dense[li]
        if getattr(self, "variant", {}).get("attn_q_block"):
            flat = P["attn_q"] @ x
            q = flat[:4096].reshape(16, 256).copy(); gate = flat[4096:].reshape(16, 256)
        else:
            qg = (P["attn_q"] @ x).reshape(16, 512)
            q = qg[:, :256].copy(); gate = qg[:, 256:]
        q = rms_norm(q, P["attn_q_norm"], self.eps)
        k = rms_norm((P["attn_k"] @ x).reshape(2, 256), P["attn_k_norm"], self.eps)
        v = (P["attn_v"] @ x).reshape(2, 256)
        q = self._rope(q, pos); k = self._rope(k, pos)
        st["K"][:, pos] = k; st["V"][:, pos] = v
        # --- QSA indexer ---
        qi = rms_norm((P["indexer.q_proj"] @ x).reshape(4, 128), P["indexer.q_norm"], self.eps)
        qi = self._rope(qi, pos)
        ki_raw = P["indexer.k_proj"] @ x
        st["idx_raw"].append(ki_raw)
        if (pos + 1) % 4 == 0:
            grp = np.mean(np.stack(st["idx_raw"][-4:]), axis=0)
            kc = rms_norm(grp[None, :], P["indexer.k_norm"], self.eps)[0]
            kc = self._rope(kc[None, :], pos - 3)[0]
            st["compK"].append(kc)
        G = len(st["compK"])
        if G > 0:
            compK = np.stack(st["compK"])
            scores = np.maximum(qi @ compK.T, 0.0).sum(axis=0) / np.sqrt(128.0)
            bg = min(2048 // 4, G)
            sel_g = np.argpartition(-scores, bg - 1)[:bg] if bg < G else np.arange(G)
        else:
            sel_g = np.array([], dtype=int)
        parts = [np.arange(4 * g, 4 * g + 4) for g in sel_g]
        parts.append(np.arange(G * 4, pos + 1))
        sel = np.concatenate(parts) if parts else np.array([pos])
        Ksel = st["K"][:, sel]; Vsel = st["V"][:, sel]
        qg2 = q.reshape(2, 8, 256)
        s = np.einsum("kgd,ksd->kgs", qg2, Ksel) * (256 ** -0.5)
        s = softmax(s, axis=-1)
        out = np.einsum("kgs,ksd->kgd", s, Vsel).reshape(16, 256)
        out = out * sigmoid(gate)
        return out.reshape(-1) @ P["attn_output"].T

    def _moe(self, x, li):
        P = self._dense[li]
        logits = P["ffn_gate_inp"] @ x
        probs = softmax(logits)
        idx = np.argpartition(-probs, self.topk - 1)[:self.topk]
        w = probs[idx]
        if not getattr(self, "variant", {}).get("no_renorm"): w = w / w.sum()
        out = np.zeros(self.H, dtype=np.float32)
        for e, wt in zip(idx, w):
            g, u, dn = self._expert(li, int(e))
            out += float(wt) * (dn @ (silu(g @ x) * (u @ x)))
        sg = silu(P["ffn_gate_shexp"] @ x) * (P["ffn_up_shexp"] @ x)
        sh = P["ffn_down_shexp"] @ sg
        out += float(sigmoid(float(P["ffn_gate_inp_shexp"] @ x))) * sh
        return out

    def step(self, tok, pos):
        self._tok_hist.append(int(tok))
        emb = read_rows(self.path, self.byname["token_embd.weight"], self.ds, tok, tok + 1)[0]
        hyper = np.concatenate([emb] * self.HC)
        for li in range(self.nlayers):
            P = self._dense_layer(li); st = self.state[li]
            if li == 1:
                hyper = hyper + self._ple(hyper, li, st)
            mixed, inj = self._gated_residual(hyper, P, "attn")
            y = self._gdn(mixed, li, st) if self.layer_types[li] == "linear_attention" else self._full_attn(mixed, pos, li, st)
            hyper = hyper + (y[None, :] * inj[:, None]).reshape(-1)
            mixed2, inj2 = self._gated_residual(hyper, P, "ffn")
            y2 = self._moe(mixed2, li)
            hyper = hyper + (y2[None, :] * inj2[:, None]).reshape(-1)
        mixed_final = self._gated_residual(hyper, None, None, final=True)
        return self._lm_head() @ mixed_final
