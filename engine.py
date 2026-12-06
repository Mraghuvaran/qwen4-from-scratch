"""From-scratch NumPy inference engine, Qwen4-35B-A3B topology (proxy dims).

No transformers / torch / llama.cpp / vLLM. Only numpy BLAS for matvec.
Implemented by hand: RMSNorm, partial RoPE, GQA full attention,
Gated-DeltaNet linear attention (recurrent delta rule, per-token decode),
fused/stacked MoE experts (top-k router + shared expert), SwiGLU, LM head.

Documented proxy divergences vs. the real checkpoint (see PLAN.md):
hyper-connection mixers, the DSA indexer, PLE/n-gram embedding and MTP are
present in the real weights but are modelled here as plain residual streams /
dense attention. They are small matmuls next to MoE+attention in cost.
"""
import atexit, os, struct, subprocess
import numpy as np

def silu(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return x / (1.0 + np.exp(-x))

def sigmoid(x):
    with np.errstate(over="ignore", invalid="ignore"):
        return 1.0 / (1.0 + np.exp(-x))

def softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)

class Cfg:
    # knob defaults = baseline implementation (deliberately naive)
    def __init__(self, **kw):
        self.dtype = "float32"
        self.layout = "orig"          # orig: W stored [out,in]; T: stored [in,out]
        self.expert_mode = "loop_sep" # loop_sep | fused | batched
        self.fuse_inproj = False
        self.rope = "onfly"           # onfly | precomp
        self.attn_impl = "loop_heads" # loop_heads | vec
        self.kv_impl = "concat"       # concat | prealloc
        self.norm_impl = "alloc"      # alloc | inplace
        self.big_split = 0            # >1: row-split large matvecs over a thread pool
        self.expert_backend = "numpy" # numpy | csharp (int8 VNNI helper process)
        self.cs_pool = 1              # helper thread-pool size when backend=csharp
        for k, v in kw.items(): setattr(self, k, v)
    def to_dict(self):
        return {k: getattr(self, k) for k in
                ("dtype","layout","expert_mode","fuse_inproj","rope","attn_impl","kv_impl","norm_impl","big_split","expert_backend","cs_pool")}

class Dims:
    def __init__(self, hidden=1024, layers=8, vocab=8192, experts=16, topk=8,
                 moe_inter=256, full_heads=8, full_kv=2, head_dim=128,
                 lin_k_heads=8, lin_k_dim=64, lin_v_heads=16, lin_v_dim=64,
                 partial_rotary=0.25, theta=10000000.0, eps=1e-6, max_pos=4096,
                 layer_types=None):
        self.__dict__.update(locals()); del self.self
        if layer_types is None:
            pat = ["linear", "linear", "linear", "full"]
            self.layer_types = [pat[i % 4] for i in range(layers)]
        else:
            self.layer_types = layer_types
        self.rotary_dim = int(head_dim * partial_rotary)

def _gen(rng, shape, scale=0.02):
    return ((rng.random(shape, dtype=np.float32) - 0.5) * 2 * scale).astype(np.float32, copy=False)

class Model:
    """Weights are drawn in a fixed order (seed-stable across knobs), then
    transformed (layout/dtype/fuse) for execution."""
    def __init__(self, dims: Dims, cfg: Cfg, seed=1234):
        d, rng = dims, np.random.default_rng(seed)
        dt = np.float32 if cfg.dtype == "float32" else np.float16
        def T(w):  # to execution layout+dtype
            w = np.ascontiguousarray(w.T) if cfg.layout == "T" else w
            return w.astype(dt, copy=False)
        def Tv(w):  # stacked expert tensor [E,out,in] -> [E,in,out]
            w = np.ascontiguousarray(w.transpose(0, 2, 1)) if cfg.layout == "T" else w
            return w.astype(dt, copy=False)
        self.dims, self.cfg = d, cfg
        self._pool = None
        if int(getattr(cfg, "big_split", 0) or 0) > 1:
            from concurrent.futures import ThreadPoolExecutor
            self._pool = ThreadPoolExecutor(max_workers=int(cfg.big_split))
        self.embed = _gen(rng, (d.vocab, d.hidden)).astype(dt)
        self.lm_head = T(_gen(rng, (d.vocab, d.hidden)))
        self.layers = []
        H = d.hidden
        for li in range(d.layers):
            L = {}
            if d.layer_types[li] == "full":
                L["q"] = T(_gen(rng, (d.full_heads * d.head_dim, H)))
                L["k"] = T(_gen(rng, (d.full_kv * d.head_dim, H)))
                L["v"] = T(_gen(rng, (d.full_kv * d.head_dim, H)))
                L["o"] = T(_gen(rng, (H, d.full_heads * d.head_dim)))
                L["qn"] = _gen(rng, (d.head_dim,), 0.1).astype(dt) + 1
                L["kn"] = _gen(rng, (d.head_dim,), 0.1).astype(dt) + 1
            else:
                qkv_dim = d.lin_k_heads * d.lin_k_dim * 2 + d.lin_v_heads * d.lin_v_dim
                z_dim = d.lin_v_heads * d.lin_v_dim
                wqkv = _gen(rng, (qkv_dim, H)); wz = _gen(rng, (z_dim, H))
                wa = _gen(rng, (d.lin_v_heads, H)); wb = _gen(rng, (d.lin_v_heads, H))
                if cfg.fuse_inproj:
                    L["in_all"] = T(np.concatenate([wqkv, wz, wa, wb], axis=0))
                    L["qkv_dim"], L["z_dim"] = qkv_dim, z_dim
                else:
                    L["qkv"] = T(wqkv); L["z"] = T(wz); L["a"] = T(wa); L["b"] = T(wb)
                L["conv"] = _gen(rng, (qkv_dim, 4), 0.1).astype(dt)
                L["A_log"] = (rng.random(d.lin_v_heads, dtype=np.float32) * 2).astype(dt)
                L["dt_bias"] = (rng.random(d.lin_v_heads, dtype=np.float32) - 2).astype(dt)
                L["lnorm"] = _gen(rng, (d.lin_v_dim,), 0.1).astype(dt) + 1
                L["out"] = T(_gen(rng, (H, d.lin_v_heads * d.lin_v_dim)))
            L["attn_norm"] = _gen(rng, (H,), 0.1).astype(dt) + 1
            L["mlp_norm"] = _gen(rng, (H,), 0.1).astype(dt) + 1
            L["router"] = T(_gen(rng, (d.experts, H)))
            L["exp_gu"] = Tv(_gen(rng, (d.experts, 2 * d.moe_inter, H)))
            L["exp_down"] = Tv(_gen(rng, (d.experts, H, d.moe_inter)))
            L["sh_gate"] = T(_gen(rng, (d.moe_inter, H)))
            L["sh_up"] = T(_gen(rng, (d.moe_inter, H)))
            L["sh_down"] = T(_gen(rng, (H, d.moe_inter)))
            L["sh_sigmoid_w"] = _gen(rng, (H,)).astype(dt)
            self.layers.append(L)
        # RoPE tables (precomp mode uses them; onfly recomputes per step)
        rd2 = d.rotary_dim // 2
        freqs = d.theta ** (-np.arange(rd2, dtype=np.float64) / max(rd2, 1))  # (rd/2,)
        ang = np.outer(np.arange(d.max_pos), freqs).astype(np.float32, copy=False)
        self.rope_cos, self.rope_sin = np.cos(ang), np.sin(ang)
        self.rope_freqs = freqs
        self._cs_proc = None
        if getattr(cfg, "expert_backend", "numpy") == "csharp":
            self._start_cs_helper()

    @staticmethod
    def _quant_rows(W):
        scale = np.max(np.abs(W), axis=-1) / 127.0
        scale = np.where(scale == 0, 1.0, scale)
        q = np.clip(np.round(W / scale[..., None]), -127, 127).astype(np.int8)
        return q, scale.astype("<f4")

    def _start_cs_helper(self):
        """Export int8 weights (dense tensors with shape header, then experts)
        and spawn the C# VNNI helper. Dense uid order mirrors helper load."""
        d = self.dims
        here = os.path.dirname(os.path.abspath(__file__))
        wpath = os.path.join(here, "cshelper-weights.bin")
        dense_arrays = []
        for li, L in enumerate(self.layers):
            if d.layer_types[li] == "full":
                seq = [L["q"], L["k"], L["v"], L["o"]]
            elif self.cfg.fuse_inproj:
                seq = [L["in_all"], L["out"]]
            else:
                seq = [L["qkv"], L["z"], L["a"], L["b"], L["out"]]
            dense_arrays += seq + [L["sh_gate"], L["sh_up"], L["sh_down"]]
        dense_arrays.append(self.lm_head)
        self._cs_uids = {}
        logicals = []
        for uid, arr in enumerate(dense_arrays):
            W = arr.astype(np.float32, copy=False)
            if self.cfg.layout == "T": W = np.ascontiguousarray(W.T)
            logicals.append(W); self._cs_uids[id(arr)] = (uid, W.shape[0])
        with open(wpath, "wb") as f:
            f.write(struct.pack("<i", len(logicals)))
            for W in logicals: f.write(struct.pack("<ii", W.shape[0], W.shape[1]))
            for W in logicals:
                q, sc = self._quant_rows(W); f.write(q.tobytes()); f.write(sc.tobytes())
            for L in self.layers:
                for key in ("exp_gu", "exp_down"):
                    W = L[key].astype(np.float32, copy=False)
                    if self.cfg.layout == "T": W = np.transpose(W, (0, 2, 1))
                    q, sc = self._quant_rows(W); f.write(q.tobytes()); f.write(sc.tobytes())
        dotnet = os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\dotnet\dotnet.exe")
        dll = os.path.join(here, "cshelper", "bin", "Release", "net8.0", "cshelper.dll")
        logf = open(os.path.join(here, "cshelper.log"), "wb")
        self._cs_proc = subprocess.Popen(
            [dotnet, "exec", dll, wpath, str(d.layers), str(d.experts), str(d.hidden),
             str(d.moe_inter), str(int(getattr(self.cfg, "cs_pool", 1) or 1))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf)
        atexit.register(lambda: self._cs_proc.poll() is None and self._cs_proc.terminate())

    def _cs_read(self, nbytes):
        buf = b""
        while len(buf) < nbytes:
            chunk = self._cs_proc.stdout.read(nbytes - len(buf))
            if not chunk: raise RuntimeError("cshelper died (see cshelper.log)")
            buf += chunk
        return buf

    def _cs_moe(self, li, x, idx, w):
        payload = (struct.pack("<iii", 0, li, len(idx)) + x.astype("<f4", copy=False).tobytes()
                   + idx.astype("<i4").tobytes() + w.astype("<f4").tobytes())
        self._cs_proc.stdin.write(payload); self._cs_proc.stdin.flush()
        return np.frombuffer(self._cs_read(self.dims.hidden * 4), dtype="<f4").astype(x.dtype, copy=False)

    def _cs_gemv(self, uid, x, rows):
        payload = struct.pack("<iii", 1, uid, len(x)) + x.astype("<f4", copy=False).tobytes()
        self._cs_proc.stdin.write(payload); self._cs_proc.stdin.flush()
        return np.frombuffer(self._cs_read(rows * 4), dtype="<f4").astype(x.dtype, copy=False)

    # ---- primitives -----------------------------------------------------
    def lin(self, x, W):
        if getattr(self.cfg, "expert_backend", "numpy") == "csharp":
            hit = getattr(self, "_cs_uids", {}).get(id(W))
            if hit is not None: return self._cs_gemv(hit[0], x, hit[1])
        if self.cfg.layout == "T":
            return x @ W
        bs = int(getattr(self.cfg, "big_split", 0) or 0)
        if bs > 1 and self._pool is not None and W.ndim == 2 and W.shape[0] >= 1024 and W.size >= 4_000_000:
            parts = np.array_split(W, bs, axis=0)
            futs = [self._pool.submit(lambda p=p: p @ x) for p in parts if p.shape[0]]
            return np.concatenate([f.result() for f in futs])
        return W @ x

    def rms(self, x, w):
        if self.cfg.norm_impl == "inplace":
            y = x.copy()
            if y.ndim == 1 and y.dtype == np.float32:
                ms = np.dot(y, y) / y.shape[-1]  # BLAS, no square temp (round-2)
            else:
                ms = np.sum(y.astype(np.float32, copy=False) ** 2, axis=-1, keepdims=True) / y.shape[-1]
            y *= (ms + self.dims.eps) ** -0.5
            y *= w
            return y
        return x * ((np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + self.dims.eps) ** -0.5) * w

    def rope_apply(self, x, pos):  # x: [heads, head_dim]
        d = self.dims
        if self.cfg.rope == "precomp":
            cos, sin = self.rope_cos[pos], self.rope_sin[pos]
        else:
            ang = (pos * self.rope_freqs).astype(np.float32, copy=False)
            cos, sin = np.cos(ang), np.sin(ang)
        y = x.copy()
        xr = y[:, :d.rotary_dim].reshape(y.shape[0], -1, 2)
        x0, x1 = xr[:, :, 0].copy(), xr[:, :, 1].copy()
        xr[:, :, 0] = x0 * cos - x1 * sin
        xr[:, :, 1] = x1 * cos + x0 * sin
        return y

    # ---- layers ----------------------------------------------------------
    def full_attn(self, x, L, st, pos):
        d = self.dims
        q = self.lin(x, L["q"]).reshape(d.full_heads, d.head_dim)
        k = self.lin(x, L["k"]).reshape(d.full_kv, d.head_dim)
        v = self.lin(x, L["v"]).reshape(d.full_kv, d.head_dim)
        q = self.rope_apply(self.rms(q, L["qn"]), pos)
        k = self.rope_apply(self.rms(k, L["kn"]), pos)
        if self.cfg.kv_impl == "prealloc":
            st["K"][:, pos] = k; st["V"][:, pos] = v
            ka, va, T = st["K"][:, :pos + 1], st["V"][:, :pos + 1], pos + 1
        else:
            st["Kl"].append(k); st["Vl"].append(v)
            ka = np.stack(st["Kl"], axis=1); va = np.stack(st["Vl"], axis=1); T = ka.shape[1]
        grp = d.full_heads // d.full_kv
        scale = d.head_dim ** -0.5
        out = np.empty((d.full_heads, d.head_dim), dtype=q.dtype)
        if self.cfg.attn_impl == "vec":
            # grouped einsum: no KV repeat copy (round-2 fix)
            qg = q.reshape(d.full_kv, grp, d.head_dim)
            s = np.einsum("kgd,ktd->kgt", qg, ka) * scale
            s = np.exp(s - s.max(axis=-1, keepdims=True)); s /= s.sum(axis=-1, keepdims=True)
            out = np.einsum("kgt,ktd->kgd", s, va).reshape(d.full_heads, d.head_dim)
        else:
            for h in range(d.full_heads):
                kvh = h // grp
                s = (ka[kvh] @ q[h]) * scale
                s = softmax(s)
                out[h] = s @ va[kvh]
        return self.lin(out.reshape(-1), L["o"])

    def linear_attn(self, x, L, st):
        d = self.dims
        if self.cfg.fuse_inproj:
            allp = self.lin(x, L["in_all"])
            qkv = silu(self._conv(allp[:L["qkv_dim"]], L, st))
            z = allp[L["qkv_dim"]:L["qkv_dim"] + L["z_dim"]]
            a = allp[L["qkv_dim"] + L["z_dim"]:L["qkv_dim"] + L["z_dim"] + d.lin_v_heads]
            b = allp[-d.lin_v_heads:]
        else:
            qkv = silu(self._conv(self.lin(x, L["qkv"]), L, st))
            z = self.lin(x, L["z"]); a = self.lin(x, L["a"]); b = self.lin(x, L["b"])
        nk, dk, nv, dv = d.lin_k_heads, d.lin_k_dim, d.lin_v_heads, d.lin_v_dim
        q = qkv[:nk * dk].reshape(nk, dk); k = qkv[nk * dk:2 * nk * dk].reshape(nk, dk)
        v = qkv[2 * nk * dk:].reshape(nv, dv)
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6)
        k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
        rep = nv // nk
        q_r, k_r = np.repeat(q, rep, axis=0), np.repeat(k, rep, axis=0)
        S = st["S"]
        beta = sigmoid(b.astype(np.float32, copy=False))
        dt = np.log1p(np.exp(a.astype(np.float32, copy=False) + L["dt_bias"].astype(np.float32, copy=False)))
        alpha = np.exp(-np.exp(L["A_log"].astype(np.float32, copy=False)) * dt)
        S *= alpha[:, None, None].astype(S.dtype, copy=False)
        pred = np.einsum("hd,hdv->hv", k_r, S)
        delta = (v.astype(np.float32, copy=False) - pred) * beta[:, None]
        S += (k_r[:, :, None] * delta[:, None, :]).astype(S.dtype, copy=False)
        out = np.einsum("hd,hdv->hv", q_r, S)
        out = self.rms(out, L["lnorm"]) * sigmoid(z.reshape(nv, dv).astype(np.float32, copy=False))
        return self.lin(out.reshape(-1).astype(x.dtype, copy=False), L["out"])

    def _conv(self, u, L, st):
        hist = st["conv_hist"]  # [4, D], row0 = current after roll
        hist[1:] = hist[:-1]; hist[0] = u
        return np.einsum("dk,kd->d", L["conv"].astype(np.float32, copy=False), hist)

    def moe(self, x, L, li=0):
        d = self.dims
        logits = self.lin(x, L["router"]).astype(np.float32, copy=False)
        probs = softmax(logits)
        idx = np.argpartition(-probs, d.topk)[:d.topk]
        w = probs[idx]; w = w / w.sum()
        I = d.moe_inter
        out = np.zeros_like(x)
        if getattr(self.cfg, "expert_backend", "numpy") == "csharp":
            out = self._cs_moe(li, x, idx, w)
        elif self.cfg.expert_mode == "batched":
            xf = x.astype(np.float32, copy=False)
            if self.cfg.layout == "T":  # stored [E,in,out], active [k,in,out]
                gu = np.einsum("khi,h->ki", L["exp_gu"][idx].astype(np.float32, copy=False), xf)
                act = silu(gu[:, :I]) * gu[:, I:]
                eo = np.einsum("kih,ki->kh", L["exp_down"][idx].astype(np.float32, copy=False), act)
            else:  # stored [E,out,in]
                gu = np.einsum("kih,h->ki", L["exp_gu"][idx].astype(np.float32, copy=False), xf)
                act = silu(gu[:, :I]) * gu[:, I:]
                eo = np.einsum("khi,ki->kh", L["exp_down"][idx].astype(np.float32, copy=False), act)
            out = (eo * w[:, None]).sum(axis=0).astype(x.dtype, copy=False)
        else:
            for j, e in enumerate(idx):
                if self.cfg.expert_mode == "fused":
                    gu = self.lin(x, L["exp_gu"][e])
                    act = silu(gu[:I].astype(np.float32, copy=False)) * gu[I:].astype(np.float32, copy=False)
                else:  # loop_sep: two matvecs per expert (baseline)
                    if self.cfg.layout == "T":  # stored [in,out]: gate is column slice
                        g = x @ L["exp_gu"][e][:, :I]; u = x @ L["exp_gu"][e][:, I:]
                    else:
                        g = L["exp_gu"][e][:I] @ x; u = L["exp_gu"][e][I:] @ x
                    act = silu(g.astype(np.float32, copy=False)) * u.astype(np.float32, copy=False)
                down_w = L["exp_down"][e]
                eo = (act.astype(down_w.dtype, copy=False) @ down_w) if self.cfg.layout == "T" else (down_w @ act.astype(down_w.dtype, copy=False))
                out += (eo.astype(np.float32, copy=False) * w[j]).astype(x.dtype, copy=False)
        # shared expert
        sg = silu(self.lin(x, L["sh_gate"]).astype(np.float32, copy=False)) * self.lin(x, L["sh_up"]).astype(np.float32, copy=False)
        sh = self.lin(sg.astype(x.dtype, copy=False), L["sh_down"])
        out = out + sh * sigmoid(np.dot(x.astype(np.float32, copy=False), L["sh_sigmoid_w"].astype(np.float32, copy=False)))
        return out

    # ---- batched prefill (round-2) ---------------------------------------
    def _mm(self, A, W):
        """Batched GEMM A[T,in] x W -> [T,out], layout-aware."""
        return A @ W if self.cfg.layout == "T" else A @ W.T

    def prefill(self, toks, st=None, want_all_logits=False, start_pos=0):
        """Process a token chunk with GEMMs. `st` must hold state exactly
        at global position `start_pos` (0 for a fresh prompt; >0 for
        chunked prefill / speculative verify). Returns (logits_last
        or all logits, state) with state identical to token-by-token step(),
        so decode can continue from st. Weights are read once per layer
        instead of once per token -- the TTFT lever."""
        d = self.dims
        T = len(toks)
        if st is None: st = self.new_state()
        x = self.embed[np.asarray(toks)].astype(np.float32, copy=False).copy()
        for li, L in enumerate(self.layers):
            lst = st[li]
            y = self.rms(x, L["attn_norm"])
            if d.layer_types[li] == "full":
                q = self._mm(y, L["q"]).reshape(T, d.full_heads, d.head_dim)
                k = self._mm(y, L["k"]).reshape(T, d.full_kv, d.head_dim)
                v = self._mm(y, L["v"]).reshape(T, d.full_kv, d.head_dim)
                q = self.rms(q, L["qn"]); k = self.rms(k, L["kn"])
                # batched partial RoPE over first rotary_dim dims
                rd = d.rotary_dim
                cos, sin = self.rope_cos[start_pos:start_pos + T], self.rope_sin[start_pos:start_pos + T]  # [T, rd/2]
                for arr in (q, k):
                    xr = arr[:, :, :rd].reshape(T, arr.shape[1], -1, 2)
                    x0, x1 = xr[:, :, :, 0].copy(), xr[:, :, :, 1].copy()
                    xr[:, :, :, 0] = x0 * cos[:, None, :] - x1 * sin[:, None, :]
                    xr[:, :, :, 1] = x1 * cos[:, None, :] + x0 * sin[:, None, :]
                ka = k.transpose(1, 0, 2); va = v.transpose(1, 0, 2)  # [kv,T,hd]
                if self.cfg.kv_impl == "prealloc":
                    lst["K"][:, start_pos:start_pos + T] = ka; lst["V"][:, start_pos:start_pos + T] = va
                    ka_all, va_all = lst["K"][:, :start_pos + T], lst["V"][:, :start_pos + T]
                else:
                    if lst["Kl"]:
                        ka_all = np.concatenate([np.stack(lst["Kl"], axis=1), ka], axis=1)
                        va_all = np.concatenate([np.stack(lst["Vl"], axis=1), va], axis=1)
                    else:
                        ka_all, va_all = ka, va
                    lst["Kl"].extend(list(ka)); lst["Vl"].extend(list(va))
                grp = d.full_heads // d.full_kv
                qg = q.reshape(T, d.full_kv, grp, d.head_dim)
                s = np.einsum("tkgd,ksd->kgts", qg, ka_all) * (d.head_dim ** -0.5)
                qpos = (start_pos + np.arange(T))[:, None]; kpos = np.arange(start_pos + T)[None, :]
                mask = kpos > qpos
                s[:, :, mask] = -1e30
                s = np.exp(s - s.max(axis=-1, keepdims=True)); s /= s.sum(axis=-1, keepdims=True)
                out = np.einsum("kgts,ksd->tkgd", s, va_all).reshape(T, -1)
                x = x + self._mm(out, L["o"]).astype(x.dtype, copy=False)
            else:
                if self.cfg.fuse_inproj:
                    allp = self._mm(y, L["in_all"])
                    u = allp[:, :L["qkv_dim"]]; z = allp[:, L["qkv_dim"]:L["qkv_dim"] + L["z_dim"]]
                    a = allp[:, L["qkv_dim"] + L["z_dim"]:L["qkv_dim"] + L["z_dim"] + d.lin_v_heads]
                    b = allp[:, -d.lin_v_heads:]
                else:
                    u = self._mm(y, L["qkv"]); z = self._mm(y, L["z"])
                    a = self._mm(y, L["a"]); b = self._mm(y, L["b"])
                # depthwise conv over time (zero history = fresh sequence)
                conv = L["conv"].astype(np.float32, copy=False)  # [D,4], col k = lag k
                hist_old = lst["conv_hist"].copy()  # rows: [u_{-1}, u_{-2}, u_{-3}, u_{-4}]
                upad = np.concatenate([hist_old[2:3], hist_old[1:2], hist_old[0:1], u], axis=0)
                cu = sum(upad[3 - lag:3 - lag + T] * conv[:, lag] for lag in range(4))
                qkv = silu(cu)
                # final conv history for decode continuation
                hist = lst["conv_hist"]
                for lag in range(4):
                    gpos = start_pos + T - 1 - lag
                    if gpos >= start_pos: hist[lag] = u[gpos - start_pos]
                    elif gpos >= 0: hist[lag] = hist_old[start_pos - 1 - gpos]
                    else: hist[lag] = 0
                nk, dk, nv, dv = d.lin_k_heads, d.lin_k_dim, d.lin_v_heads, d.lin_v_dim
                q = qkv[:, :nk * dk].reshape(T, nk, dk)
                k = qkv[:, nk * dk:2 * nk * dk].reshape(T, nk, dk)
                v = qkv[:, 2 * nk * dk:].reshape(T, nv, dv)
                q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-6)
                k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-6)
                rep = nv // nk
                S = lst["S"]
                outs = np.empty((T, nv, dv), dtype=np.float32)
                Alog = np.exp(L["A_log"].astype(np.float32, copy=False))
                for t in range(T):
                    q_r = np.repeat(q[t], rep, axis=0); k_r = np.repeat(k[t], rep, axis=0)
                    beta = sigmoid(b[t].astype(np.float32, copy=False))
                    dtv = np.log1p(np.exp(a[t].astype(np.float32, copy=False) + L["dt_bias"].astype(np.float32, copy=False)))
                    S *= np.exp(-Alog * dtv)[:, None, None].astype(S.dtype, copy=False)
                    pred = np.einsum("hd,hdv->hv", k_r, S)
                    delta = (v[t].astype(np.float32, copy=False) - pred) * beta[:, None]
                    S += (k_r[:, :, None] * delta[:, None, :]).astype(S.dtype, copy=False)
                    outs[t] = np.einsum("hd,hdv->hv", q_r, S)
                outs = self.rms(outs, L["lnorm"]) * sigmoid(z.reshape(T, nv, dv).astype(np.float32, copy=False))
                x = x + self._mm(outs.reshape(T, -1), L["out"]).astype(x.dtype, copy=False)
            # --- MoE batched (grouped experts) ---
            y2 = self.rms(x, L["mlp_norm"])
            logits_r = self._mm(y2, L["router"]).astype(np.float32, copy=False)
            logits_r -= logits_r.max(axis=-1, keepdims=True)
            probs = np.exp(logits_r); probs /= probs.sum(axis=-1, keepdims=True)
            topk_idx = np.argpartition(-probs, d.topk, axis=-1)[:, :d.topk]
            topk_w = np.take_along_axis(probs, topk_idx, axis=-1)
            topk_w /= topk_w.sum(axis=-1, keepdims=True)
            moe_out = np.zeros_like(x)
            I = d.moe_inter
            for e in range(d.experts):
                pos_idx, slot = np.where(topk_idx == e)
                if pos_idx.size == 0: continue
                xe = y2[pos_idx]
                gu = self._mm(xe, L["exp_gu"][e])
                act = silu(gu[:, :I].astype(np.float32, copy=False)) * gu[:, I:].astype(np.float32, copy=False)
                eo = self._mm(act, L["exp_down"][e])
                moe_out[pos_idx] += eo * topk_w[pos_idx, slot][:, None].astype(x.dtype, copy=False)
            sg = silu(self._mm(y2, L["sh_gate"]).astype(np.float32, copy=False)) * self._mm(y2, L["sh_up"]).astype(np.float32, copy=False)
            sh = self._mm(sg, L["sh_down"])
            gate_s = sigmoid(y2.astype(np.float32, copy=False) @ L["sh_sigmoid_w"].astype(np.float32, copy=False))
            x = x + (moe_out + sh * gate_s[:, None].astype(x.dtype, copy=False)).astype(x.dtype, copy=False)
        xf = self.rms(x, np.ones(d.hidden, dtype=x.dtype))
        if want_all_logits:
            return self._mm(xf, self.lm_head).astype(np.float32, copy=False), st
        return self._mm(xf[-1:], self.lm_head)[0].astype(np.float32, copy=False), st

    # ---- forward ---------------------------------------------------------
    def new_state(self):
        d = self.dims; st = []
        for lt in d.layer_types:
            s = {}
            if lt == "full":
                if self.cfg.kv_impl == "prealloc":
                    s["K"] = np.zeros((d.full_kv, d.max_pos, d.head_dim), dtype=self.embed.dtype)
                    s["V"] = np.zeros((d.full_kv, d.max_pos, d.head_dim), dtype=self.embed.dtype)
                else:
                    s["Kl"], s["Vl"] = [], []
            else:
                s["S"] = np.zeros((d.lin_v_heads, d.lin_k_dim, d.lin_v_dim), dtype=np.float32)
                qkv_dim = d.lin_k_heads * d.lin_k_dim * 2 + d.lin_v_heads * d.lin_v_dim
                s["conv_hist"] = np.zeros((4, qkv_dim), dtype=np.float32)
            st.append(s)
        return st

    def step(self, tok, st, pos):
        d = self.dims
        x = self.embed[tok].astype(np.float32 if self.cfg.dtype == "float32" else np.float16, copy=True)
        # NOTE: embed rows are drawn in model dtype; compute width follows cfg
        for li, L in enumerate(self.layers):
            y = self.rms(x, L["attn_norm"])
            x = x + (self.full_attn(y, L, st[li], pos) if d.layer_types[li] == "full"
                     else self.linear_attn(y, L, st[li])).astype(x.dtype, copy=False)
            x = x + self.moe(self.rms(x, L["mlp_norm"]), L, li).astype(x.dtype, copy=False)
        x = self.rms(x, np.ones(d.hidden, dtype=x.dtype))
        logits = self.lin(x, self.lm_head)
        return logits.astype(np.float32, copy=False)
