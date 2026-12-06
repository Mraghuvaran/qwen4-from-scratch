import collections, glob, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_reader import inventory
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quant-q4k", "UD-Q4_K_M")
path = os.path.join(root, "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
meta, tensors, ds = inventory(path, read_bytes=64 * 1024 * 1024)
by_blk = collections.defaultdict(list)
for t in tensors:
    m = re.match(r"blk\.(\d+)\.", t["name"])
    by_blk[int(m.group(1)) if m else -1].append(t)
print("blocks present:", sorted(by_blk.keys()))
print("missing blk indices in 0..40:", [i for i in range(41) if i not in by_blk])
for b in sorted(by_blk):
    if b >= 0: print(f"blk{b}: {len(by_blk[b])} tensors")
print("== non-blk tensors ==")
for t in by_blk[-1]: print(" ", t["name"], t["shape"], t["type_name"])
print("== blk.3 (full attn) ==")
for t in by_blk.get(3, []): print(" ", t["name"], t["shape"], t["type_name"])
print("== blk.40 (MTP?) ==")
for t in by_blk.get(40, []): print(" ", t["name"], t["shape"], t["type_name"])
print("== expert tensor types by layer (gate_exps) ==")
for b in range(41):
    for t in by_blk.get(b, []):
        if t["name"].endswith("ffn_gate_exps.weight"): print(f"blk{b} gate_exps {t['type_name']} {t['shape']}")
