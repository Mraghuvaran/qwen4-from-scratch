"""Text-in / text-out wrapper for the pure C++17 Qwen4-35B-A3B engine (native/qwen4_infer.exe)."""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bpe_tokenizer import Tokenizer

DEFAULT_MODEL = os.path.join(
    HERE, "quant-q4k", "UD-Q4_K_M", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
)
DEFAULT_EXE = os.path.join(HERE, "native", "qwen4_infer.exe")


def main():
    ap = argparse.ArgumentParser(description="Run Qwen4-35B-A3B via native C++ engine")
    ap.add_argument("prompt", nargs="?", default="What is the capital of France?", help="User prompt")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Path to GGUF (shard 1 if split)")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--max-pos", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raw", action="store_true", help="Do not wrap prompt in ChatML tags")
    args = ap.parse_args()

    tok = Tokenizer()
    text = args.prompt if args.raw else f"<|im_start|>user\n{args.prompt}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok.encode(text)

    cmd = [
        DEFAULT_EXE,
        "--model", args.model,
        "--tokens", ",".join(str(i) for i in ids),
        "--max-tokens", str(args.max_tokens),
        "--max-pos", str(args.max_pos),
        "--threads", str(args.threads),
        "--temp", str(args.temp),
        "--top-k", str(args.top_k),
        "--top-p", str(args.top_p),
        "--seed", str(args.seed),
        "--stream-ids",
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    gen_ids = []
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        tid = int(line)
        gen_ids.append(tid)
        if tid in (248046, 248044):
            break
        sys.stdout.write(tok.decode([tid]))
        sys.stdout.flush()
    proc.wait()
    sys.stdout.write("\n")
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
