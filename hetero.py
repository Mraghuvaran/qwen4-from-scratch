"""Heterogeneous dispatch planner for the from-scratch engine.

Devices probed on this machine (Ryzen AI 9 HX PRO 370):
- CPU 12C/24T: numpy/OpenBLAS. Owns recurrent GDN state updates (small,
  latency-sensitive, sequential), router, norms, embedding lookup.
- iGPU Radeon 890M: hand-written WGSL matvec in browser (webgpu-bench.html)
  and/or Vulkan compute. Owns large dense matvecs (MoE experts, LM head,
  attention projections) IF measured GB/s beats CPU GEMV score in BENCH.
- NPU "NPU Compute Accelerator Device" (XDNA): present in DXGI/PnP.
  Raw XDNA access on Windows normally goes through Windows ML / VitisAI EP
  with an ONNX graph - that is an existing framework, against the brief.
  So the NPU slot is *probed and planned for* (small int8-friendly ops:
  router GEMV, gating) but execution falls back to CPU until a from-scratch
  WinML/UDF-free path is proven. No silent fakery: device_for() reports it.
"""
import importlib.util

def probe_npu_stack():
    """What would a from-scratch NPU path need? Report what's actually here."""
    return {
        "onnxruntime": importlib.util.find_spec("onnxruntime") is not None,
        "onnx": importlib.util.find_spec("onnx") is not None,
        "note": "NPU device present (PnP ComputeAccelerator). Without WinML/VitisAI "
                "frameworks there is no documented raw XDNA submission API on Windows; "
                "planner assigns NPU-candidate ops to CPU and says so.",
    }

# Filled from measured sweeps (CPU: run_100 best threads; iGPU: webgpu-bench.html).
# Measured: CPU GEMV 8192x2048 = 36.7 GB/s (1 thread), 51.9 (12t);
# iGPU WGSL 8192x2048 = 50.5 GB/s (wg128 rows2), 4096x2048 = 43.9 GB/s.
# iGPU wins vs the engine's 1-thread CPU path on large matvecs only.
MEASURED_GB_S = {"cpu_gemv": 36.7, "igpu_wgsl": 50.5}

OP_PLACEMENT = {
    # op: (preferred device, reason)
    "embedding_lookup": ("cpu", "single row gather, latency-bound"),
    "router_gemv[256x2048]": ("cpu", "tiny; NPU-candidate if raw path lands"),
    "gdn_state_update": ("cpu", "sequential recurrence, small per-head ops"),
    "gdn_in_proj[2048x2048]": ("igpu", "large dense matvec, bandwidth-bound"),
    "full_attn_scores": ("cpu", "seq-dependent shapes, KV resident on CPU"),
    "moe_experts_top8": ("igpu", "8 fused 512x2048 + 2048x512 matvecs/token"),
    "shared_expert": ("igpu", "dense matvecs"),
    "lm_head[248320x2048]": ("igpu", "largest single matvec; split rows CPU/iGPU by measured GB/s"),
    "rmsnorm_rope": ("cpu", "elementwise on live activations; avoid transfer"),
}

def device_for(op):
    pref, why = OP_PLACEMENT.get(op, ("cpu", "default"))
    if pref == "igpu" and (MEASURED_GB_S["igpu_wgsl"] is None or
            (MEASURED_GB_S["cpu_gemv"] is not None and MEASURED_GB_S["igpu_wgsl"] < MEASURED_GB_S["cpu_gemv"])):
        return "cpu", f"{op}: iGPU not proven faster ({MEASURED_GB_S}); fallback. {why}"
    return pref, f"{op}: {why}"

if __name__ == "__main__":
    print("NPU stack probe:", probe_npu_stack())
    for op in OP_PLACEMENT: print(device_for(op))
