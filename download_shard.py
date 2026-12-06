"""Parallel-range downloader (HF CDN throttles per-connection ~1.5MB/s;
4 conns measured 5.4MB/s aggregate). Chunked 16MB parts, resumable:
completed part files are skipped on re-run, then concatenated."""
import os, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

SHARD = sys.argv[2] if len(sys.argv) > 2 else "00001"
URL = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/"
       f"UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-{SHARD}-of-00002.gguf")
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "quant-q4k", f"parts-{SHARD}")
FINAL = os.path.join(HERE, "quant-q4k", "UD-Q4_K_M", f"Qwen4-35B-A3B-UD-Q4_K_M-{SHARD}-of-00002.gguf")
CHUNK = 16 * 1024 * 1024
WORKERS = int(sys.argv[1]) if len(sys.argv) > 1 else 16

def total_size():
    req = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Length"])

def fetch(i, s, e, nparts):
    path = os.path.join(OUTDIR, f"part{i:05d}")
    want = e - s + 1
    if os.path.exists(path) and os.path.getsize(path) == want:
        return i, True
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={s}-{e}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                data = r.read()
            if len(data) != want: raise IOError(f"short read {len(data)} != {want}")
            tmp = path + ".tmp"
            with open(tmp, "wb") as f: f.write(data)
            os.replace(tmp, path)
            return i, True
        except Exception as ex:
            if attempt == 3: return i, False
            time.sleep(2 * (attempt + 1))
    return i, False

def main():
    os.makedirs(OUTDIR, exist_ok=True); os.makedirs(os.path.dirname(FINAL), exist_ok=True)
    size = total_size(); n = (size + CHUNK - 1) // CHUNK
    print(f"total={size/1e9:.2f}GB chunks={n} workers={WORKERS}", flush=True)
    t0 = time.time(); done = 0; failed = []
    todo = [(i, i * CHUNK, min(size, (i + 1) * CHUNK) - 1) for i in range(n)]
    # count already-present chunks as done for progress
    have = sum(1 for i, s, e in todo if os.path.exists(os.path.join(OUTDIR, f"part{i:05d}")) and os.path.getsize(os.path.join(OUTDIR, f"part{i:05d}")) == e - s + 1)
    print(f"resuming: {have}/{n} chunks present", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, i, s, e, n): i for i, s, e in todo}
        for f in as_completed(futs):
            i, ok = f.result(); done += 1
            if not ok: failed.append(futs[f])
            if done % 40 == 0 or done == n:
                el = time.time() - t0; got = sum(os.path.getsize(os.path.join(OUTDIR, f"part{j:05d}")) for j in range(n) if os.path.exists(os.path.join(OUTDIR, f"part{j:05d}")))
                print(f"{done}/{n} chunks, {got/1e9:.2f}GB, {got/el/1e6:.1f}MB/s avg, elapsed {el:.0f}s", flush=True)
    if failed:
        print(f"FAILED chunks (rerun to resume): {failed[:20]}", flush=True); sys.exit(2)
    print("concatenating...", flush=True)
    with open(FINAL, "wb") as out:
        for i in range(n):
            with open(os.path.join(OUTDIR, f"part{i:05d}"), "rb") as fh:
                while True:
                    buf = fh.read(8 * 1024 * 1024)
                    if not buf: break
                    out.write(buf)
    assert os.path.getsize(FINAL) == size, (os.path.getsize(FINAL), size)
    for i in range(n): os.remove(os.path.join(OUTDIR, f"part{i:05d}"))
    print(f"DOWNLOAD_DONE {FINAL} {size/1e9:.2f}GB in {(time.time()-t0)/60:.1f}min", flush=True)

if __name__ == "__main__": main()
