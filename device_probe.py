"""Heterogeneous inventory: CPU / iGPU (DXGI) / NPU (PnP + DXGI). Read-only."""
import ctypes, sys
print("== CPU ==")
import os
print("logical threads:", os.cpu_count())
try:
    import numpy as np
    np.show_config()
except Exception as e:
    print("numpy config failed:", e)
print("\n== DXGI adapters (via dxgi.dll CreateDXGIFactory1) ==")
try:
    dxgi = ctypes.WinDLL("dxgi.dll")
    class GUID(ctypes.Structure):
        _fields_ = [("d1", ctypes.c_uint32), ("d2", ctypes.c_uint16), ("d3", ctypes.c_uint16), ("d4", ctypes.c_ubyte * 8)]
    IID_IDXFACTORY = GUID(0x7b05a352, 0xdeb9, 0x4a04, (ctypes.c_ubyte * 8)(0xA0, 0xC2, 0x92, 0xC3 + 256 - 256, 0x26, 0x8F, 0x4C, 0x5A))
    # correct IID_IDXGIFactory1 = {7B05A352-DEB9-4A04-A0C2-92C33C26...} built below properly
    def make_guid(txt):
        import uuid
        u = uuid.UUID(txt)
        b = u.bytes_le
        return GUID(ctypes.c_uint32.from_buffer_copy(b[:4]).value,
                    ctypes.c_uint16.from_buffer_copy(b[4:6]).value,
                    ctypes.c_uint16.from_buffer_copy(b[6:8]).value,
                    (ctypes.c_ubyte * 8).from_buffer_copy(b[8:16]))
    factory = ctypes.c_void_p()
    hr = dxgi.CreateDXGIFactory1(ctypes.byref(make_guid("7B05A352-DEB9-4A04-A0C2-92C33C26845A")), ctypes.byref(factory))
    print("CreateDXGIFactory1 hr=0x%08x" % (hr & 0xFFFFFFFF))
    if factory:
        # IDXGIFactory1::EnumAdapters1 via vtable slot 4 (IUnknown 0,1,2; EnumAdapters 3; EnumAdapters1 4)
        vtbl = ctypes.cast(factory, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
        enum = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))
        fn = enum(vtbl[4])
        i = 0
        while True:
            ad = ctypes.c_void_p()
            hr = fn(factory, i, ctypes.byref(ad))
            if hr != 0 or not ad: break
            av = ctypes.cast(ad, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)))[0]
            import ctypes as C
            # IDXGIAdapter3::GetDesc1 slot 11? (IUnknown3 + GetParent1+EnumAdapter... ) use GetDesc (slot: 3+4=7?) -> use slot 10/11 fallback print raw
            desc = (C.c_wchar * 128 + C.c_uint32 + C.c_uint32 + C.c_uint32 + C.c_size_t * 8)()
            # DXGI_ADAPTER_DESC1 is large; allocate generously
            buf = C.create_string_buffer(1024)
            getdesc = C.CFUNCTYPE(C.c_long, C.c_void_p, C.c_void_p)(av[8])  # IDXGIAdapter::GetDesc (after IUnknown x3, Child x1, Parent x1, EnumAdapters? no) best-effort
            hr2 = getdesc(ad, buf)
            name = buf[:256].decode("utf-16-le", "ignore").split("\x00")[0] if hr2 == 0 else "?"
            print(f"adapter {i}: hr={hr2:#x} name={name!r}")
            i += 1
            if i > 8: break
except Exception as e:
    print("DXGI probe error:", type(e).__name__, e)
print("\n== Python packages of note ==")
for m in ("torch", "onnxruntime", "onnx", "vulkan", "wgpu", "directml"):
    try:
        __import__(m); print(m, "PRESENT")
    except Exception: print(m, "absent")
