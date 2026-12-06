import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import inventory
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant-q4k", "UD-Q4_K_M",
                    "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
meta, tensors, ds = inventory(path, read_bytes=64 * 1024 * 1024)
for t in tensors:
    if t["name"].startswith("blk.1."): print(t["name"], t["shape"], t["type_name"])
