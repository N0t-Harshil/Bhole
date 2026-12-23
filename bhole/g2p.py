"""English text -> phoneme string for the TTS (graphemes to phonemes, "G2P").

Pipeline: verbalize (numbers, units, dates ...) -> split into words and punctuation -> pronunciation dictionary
-> suffix rules ('s, -s, -ed, -ing) on dictionary stems -> a small neural model for words no rule covers.

The dictionary is misaki's US gold + silver lexicon (hexgrad/misaki, Apache-2.0), the same phoneme alphabet Kokoro-82M
reads, so the TTS teacher can be driven with exactly the phonemes this module produces. The out-of-vocabulary model
(G2PNet, ~0.8M parameters) is trained here from that lexicon. Both travel inside the TTS file.

Output format: words joined by single spaces, punctuation attached to the word before it, e.g.
    "Is it 5 o'clock?" -> "ˌɪz ɪt fˈIv əklˈɑk?"
"""
import gzip
import json
import math
import re

import sys

try:
    if "bhole.onnx_tts" in sys.modules and "torch" not in sys.modules:
        raise ImportError  # imported by the ONNX runtime: keep PyTorch out of the process (~300 MB less RAM)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _no_grad = torch.no_grad()
except ImportError:  # the ONNX runtime (bhole/onnx_tts.py) runs this text front end without PyTorch
    torch = F = None

    class nn:  # noqa: N801 - stand-in so the G2PNet class statement still runs
        Module = object

    def _no_grad(f):
        return f

PUNCT = ';:,.!?—…"()'
# phoneme alphabet of misaki's US English (every symbol that occurs in the lexicon) + punctuation + space
PHONES = sorted(set("ɐɑɒæβbcdðefhijklmnoprstuvwxyzçɔɕɖʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲᵊᵻAIOQSTWY")
                ) + list(PUNCT) + [" "]
PAD, BOS, EOS = 0, 1, 2
SYMBOLS = ["<pad>", "<bos>", "<eos>"] + PHONES
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
LETTERS = "abcdefghijklmnopqrstuvwxyz'-"
LET2ID = {c: i + 3 for i, c in enumerate(LETTERS)}  # 0 pad, 1 bos, 2 eos

_WORD = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*|[" + re.escape(PUNCT) + r"]")


def phone_ids(ps: str) -> list[int]:
    """Phoneme string -> ids with <bos>/<eos>; unknown symbols are dropped."""
    return [BOS] + [SYM2ID[c] for c in ps if c in SYM2ID] + [EOS]


# ---------------------------------------------------------------- lexicon

def lexicon_from_misaki(gold_path, silver_path) -> dict:
    """misaki us_gold/us_silver json -> {word: phonemes}; gold wins; heteronyms use their DEFAULT reading."""
    lex = {}
    for path in (silver_path, gold_path):
        for w, v in json.load(open(path, encoding="utf-8")).items():
            if isinstance(v, dict):
                v = v.get("DEFAULT")
            if v:
                lex[w] = v
    return lex


def pack_lexicon(lex: dict) -> bytes:
    return gzip.compress("\n".join(f"{w}\t{p}" for w, p in sorted(lex.items())).encode("utf-8"))


def unpack_lexicon(blob: bytes) -> dict:
    return dict(line.split("\t", 1) for line in gzip.decompress(blob).decode("utf-8").split("\n") if line)


# ---------------------------------------------------------------- out-of-vocabulary model

class G2PNet(nn.Module):
    """Letters -> phonemes, a small transformer encoder-decoder with greedy decoding."""

    def __init__(self, d=128, enc=2, dec=2, heads=4, ff=384, max_len=48):
        super().__init__()
        self.config = dict(d=d, enc=enc, dec=dec, heads=heads, ff=ff, max_len=max_len)
        self.max_len = max_len
        self.src = nn.Embedding(len(LETTERS) + 3, d)
        self.tgt = nn.Embedding(len(SYMBOLS), d)
        self.pos = nn.Embedding(max_len + 2, d)
        self.net = nn.Transformer(d, heads, enc, dec, ff, dropout=0.1, batch_first=True, norm_first=True)
        self.out = nn.Linear(d, len(SYMBOLS))

    def _src(self, x):
        return self.src(x) + self.pos(torch.arange(x.shape[1], device=x.device))

    def forward(self, x, y_in):
        T = y_in.shape[1]
        causal = torch.triu(torch.full((T, T), float("-inf"), device=x.device), 1)
        h = self.net(self._src(x), self.tgt(y_in) + self.pos(torch.arange(T, device=x.device)),
                     tgt_mask=causal, src_key_padding_mask=x == 0, tgt_key_padding_mask=y_in == 0,
                     memory_key_padding_mask=x == 0)
        return self.out(h)

    @_no_grad
    def predict(self, words: list[str]) -> list[str]:
        if not words:
            return []
        dev = self.out.weight.device
        xs = [[BOS] + [LET2ID[c] for c in w.lower() if c in LET2ID][: self.max_len] + [EOS] for w in words]
        x = torch.zeros(len(xs), max(map(len, xs)), dtype=torch.long, device=dev)
        for i, s in enumerate(xs):
            x[i, : len(s)] = torch.tensor(s)
        mem = self.net.encoder(self._src(x), src_key_padding_mask=x == 0)
        y = torch.full((len(xs), 1), BOS, dtype=torch.long, device=dev)
        done = torch.zeros(len(xs), dtype=torch.bool, device=dev)
        for _ in range(self.max_len):
            T = y.shape[1]
            causal = torch.triu(torch.full((T, T), float("-inf"), device=dev), 1)
            h = self.net.decoder(self.tgt(y) + self.pos(torch.arange(T, device=dev)), mem, tgt_mask=causal,
                                 memory_key_padding_mask=x == 0)
            nxt = self.out(h[:, -1]).argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            y = torch.cat([y, nxt[:, None]], 1)
            done |= nxt == EOS
            if done.all():
                break
        res = []
        for row in y[:, 1:].tolist():
            s = []
            for t in row:
                if t in (EOS, PAD):
                    break
                if t > EOS:
                    s.append(SYMBOLS[t])
            res.append("".join(s))
        return res


def train_g2p(lex: dict, steps=30000, batch=256, lr=1e-3, device="cuda", log=print, **kw) -> tuple:
    """Train G2PNet on lower-case alphabetic lexicon entries. Returns (model, held-out word accuracy)."""
    import random

    rng = random.Random(0)
    pairs = sorted({(w.lower(), p) for w, p in lex.items() if re.fullmatch(r"[A-Za-z'\-]{1,40}", w)
                    and all(c in SYM2ID for c in p) and len(p) <= 46})
    rng.shuffle(pairs)
    dev_pairs, train_pairs = pairs[:2000], pairs[2000:]
    model = G2PNet(**kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def tensors(chunk):
        xs = [[BOS] + [LET2ID[c] for c in w] + [EOS] for w, _ in chunk]
        ys = [phone_ids(p) for _, p in chunk]
        x = torch.zeros(len(chunk), max(map(len, xs)), dtype=torch.long)
        y = torch.zeros(len(chunk), max(map(len, ys)), dtype=torch.long)
        for i, (a, b) in enumerate(zip(xs, ys)):
            x[i, : len(a)], y[i, : len(b)] = torch.tensor(a), torch.tensor(b)
        return x.to(device), y.to(device)

    def accuracy():
        model.eval()
        hits = sum(h == p for i in range(0, len(dev_pairs), 500)
                   for h, (_, p) in zip(model.predict([w for w, _ in dev_pairs[i: i + 500]]), dev_pairs[i: i + 500]))
        model.train()
        return hits / len(dev_pairs)

    model.train()
    for step in range(1, steps + 1):
        x, y = tensors(rng.sample(train_pairs, batch))
        cur = lr * min(1.0, step / 1000) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
        for g in opt.param_groups:
            g["lr"] = cur
        logits = model(x, y[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y[:, 1:].reshape(-1), ignore_index=PAD,
                               label_smoothing=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 2000 == 0 or step == steps:
            log(f"g2p step {step} | loss {loss.item():.3f} | held-out word accuracy {accuracy():.3f}")
    model.eval()
    return model, accuracy()


# ---------------------------------------------------------------- the phonemizer

_VOWELS = set("AIOQWYaeiouæɐɑɒɔəɚɛɜɪʊʌᵊᵻ")
# reduced function words: (before a consonant, before a vowel); the lexicon lists their citation forms ("a" = /ˈA/)
_FUNCTION = {"a": ("ɐ", "ɐ"), "the": ("ðə", "ði")}
_LETTER_NAMES = {}  # spoken letter names that verbalize() writes ("ay", "bee" ...) -> the letter's lexicon entry

_NAMES = {"bhole": "bˈOlˌA"}  # its own name, missing from the dictionary: "BOH-lay"


class G2P:
    """phonemize(text) -> phoneme string. lexicon: {word: phonemes}; net: G2PNet or None (unknown words skipped)."""

    def __init__(self, lexicon: dict, net: G2PNet | None = None):
        self.lex, self.net = lexicon, net
        self.cache: dict[str, str] = {}

    def _lookup(self, w: str):
        for k in (w, w.lower(), w.capitalize()):
            if k in self.lex:
                return self.lex[k]
        return _NAMES.get(w.lower())

    def _suffix(self, w: str):
        """Dictionary stem + regular English suffix (misaki-style rules, simplified)."""
        lw = w.lower()
        if lw.endswith("'s") and (p := self._lookup(w[:-2])):
            return p + ("ɪz" if p[-1] in "szʃʒʧʤ" else "s" if p[-1] in "ptkfθ" else "z")
        if lw.endswith("ies") and len(lw) > 4 and (p := self._lookup(w[:-3] + "y")):
            return p[:-1] + "iz" if p.endswith("i") else p + "z"
        if lw.endswith("s") and len(lw) > 3:
            for stem in (w[:-1], w[:-2] if lw.endswith("es") else None):
                if stem and (p := self._lookup(stem)):
                    return p + ("ᵻz" if p[-1] in "szʃʒʧʤ" else "s" if p[-1] in "ptkfθ" else "z")
        if lw.endswith("ed") and len(lw) > 4:
            for stem in (w[:-2], w[:-1], w[:-3] if len(w) > 5 and w[-3] == w[-4] else None):
                if stem and (p := self._lookup(stem)):
                    return p + ("ᵻd" if p[-1] in "td" else "t" if p[-1] in "pkfθsʃʧ" else "d")
        if lw.endswith("ing") and len(lw) > 5:
            for stem in (w[:-3], w[:-3] + "e", w[:-4] if w[-4] == w[-5] else None):
                if stem and (p := self._lookup(stem)):
                    return p + "ɪŋ"
        return None

    def word(self, w: str) -> str | None:
        w = w.replace("’", "'")
        if w in self.cache:
            return self.cache[w]
        p = self._lookup(w)
        if p is None and w.lower() in _LETTER_NAMES:
            p = self._lookup(_LETTER_NAMES[w.lower()])
        p = p or self._suffix(w)
        if p is None and "-" in w:
            parts = [self.word(x) for x in w.split("-") if x]
            p = " ".join(x for x in parts if x) or None
        if p is None and self.net is not None:
            p = self.net.predict([w])[0] or None
        self.cache[w] = p
        return p

    def phonemize(self, text: str) -> str:
        from .verbalize import verbalize

        from .text import _spell_match

        text = verbalize(text).replace("“", '"').replace("”", '"').replace("–", "—").replace("...", "…")
        text = re.sub(r"(\d[\d,]*)(?:\.(\d+))?", _spell_match, text)
        toks = _WORD.findall(text)
        out = []
        for i, tok in enumerate(toks):
            if tok in PUNCT:
                if out:
                    out[-1] += tok
                continue
            lw = tok.lower()
            if lw in _FUNCTION:
                nxt = next((self.word(t) for t in toks[i + 1:] if t not in PUNCT), None) or ""
                p = _FUNCTION[lw][bool(nxt) and nxt.lstrip("ˈˌ")[:1] in _VOWELS]
            else:
                p = self.word(tok)
            if p:
                out.append(p)
        return " ".join(out)


def _letter_names():
    from .verbalize import LETTERS as names

    _LETTER_NAMES.update({v: k.upper() for k, v in names.items() if len(v) > 1 or v in ("ar",)})


_letter_names()


def build_g2p(blob: dict | None, device="cpu") -> G2P:
    """From the 'g2p' entry of a TTS file: {lexicon: bytes, net: {config, state}}."""
    net = None
    if blob.get("net"):
        net = G2PNet(**blob["net"]["config"])
        net.load_state_dict({k: v.float() for k, v in blob["net"]["state"].items()})
        net.to(device).eval()
    return G2P(unpack_lexicon(blob["lexicon"]), net)
