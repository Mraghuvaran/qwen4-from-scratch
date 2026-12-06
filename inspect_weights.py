import json, collections, re, os, sys
p = os.path.join(os.path.dirname(__file__), "model-config", "model.safetensors.index.json")
idx = json.load(open(p)); wm = idx["weight_map"]
print("total tensors", len(wm), "shards", len(set(wm.values())), "total_size", idx.get("metadata"))
def pat(k):
    k = re.sub(r"layers\.\d+", "layers.N", k)
    k = re.sub(r"experts\.\d+", "experts.E", k)
    return k
c = collections.Counter(pat(k) for k in wm if "language_model" in k or k.startswith("lm_head"))
for k, v in sorted(c.items()): print(v, k)
for L in (0, 2, 3):
    print(f"== layer {L} (non-expert) ==")
    for k in sorted(wm):
        if f"language_model.layers.{L}." in k and ".experts." not in k: print(" ", k)
print("== expert example ==")
for k in sorted(wm):
    if "layers.0." in k and "experts.0." in k: print(" ", k)
print("== non-layer keys ==")
for k in sorted(wm):
    if "language_model" in k and ".layers." not in k: print(" ", k)
    if k.startswith("lm_head"): print(" ", k)
print("== mtp / ple / hc / indexer / ngram sample ==")
for k in sorted(wm):
    if any(s in k for s in ("mtp", "ple", "indexer", "ngram", "hc")) and "layers.0." not in k:
        print(" ", k)
