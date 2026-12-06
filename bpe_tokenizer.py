"""Byte-level BPE tokenizer from scratch (vocab.json + merges.txt + the exact
pre-tokenizer split pattern from tokenizer.json). No tokenizers library."""
import json, os
import regex as re

HERE = os.path.dirname(os.path.abspath(__file__))
PAT = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

class Tokenizer:
    def __init__(self, tokdir=None):
        tokdir = tokdir or os.path.join(HERE, "model-config", "tokenizer-compat")
        self.vocab = json.load(open(os.path.join(tokdir, "vocab.json"), encoding="utf-8"))
        self.id_to_tok = {i: t for t, i in self.vocab.items()}
        self.ranks = {}
        with open(os.path.join(tokdir, "merges.txt"), encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\n")
                if not line or line.startswith("#"): continue
                a, b = line.split(" ", 1); self.ranks[(a, b)] = len(self.ranks)
        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        cfg = json.load(open(os.path.join(HERE, "model-config", "tokenizer_config.json"), encoding="utf-8"))
        self.specials = {v["content"]: int(k) for k, v in cfg.get("added_tokens_decoder", {}).items()}
        self.special_ids = {v: k for k, v in self.specials.items()}
        self._cache = {}

    def _bpe(self, word):
        if word in self._cache: return self._cache[word]
        chars = list(word)
        while len(chars) > 1:
            best = None; best_rank = None
            for i in range(len(chars) - 1):
                r = self.ranks.get((chars[i], chars[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r; best = i
            if best is None: break
            chars = chars[:best] + [chars[best] + chars[best + 1]] + chars[best + 2:]
        ids = [self.vocab[c] for c in chars]
        self._cache[word] = ids
        return ids

    def _encode_piece(self, text):
        ids = []
        for piece in re.findall(PAT, text):
            uni = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            ids += self._bpe(uni)
        return ids

    def encode(self, text):
        if not self.specials: return self._encode_piece(text)
        pat = "(" + "|".join(re.escape(s) for s in sorted(self.specials, key=len, reverse=True)) + ")"
        ids = []
        for part in re.split(pat, text):
            if part in self.specials: ids.append(self.specials[part])
            elif part: ids += self._encode_piece(part)
        return ids

    def decode(self, ids):
        out = b""
        for i in ids:
            if i in self.special_ids: out += self.special_ids[i].encode("utf-8")
            else: out += bytes(self.byte_decoder[c] for c in self.id_to_tok[i])
        return out.decode("utf-8", "replace")
