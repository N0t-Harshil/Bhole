"""OnnxTTS for the browser. ONNX Runtime Web only runs asynchronously, so say() is repeated here with awaits; everything else
(text front end, durations, waveform head) is the released bhole package, unchanged."""
import re
import sys
import types

import numpy as np

sys.modules["onnxruntime"] = types.ModuleType("onnxruntime")  # imported by bhole.onnx_tts, replaced by run() below
from bhole import onnx_tts as B
from bhole.g2p import BOS, EOS, LET2ID, PAD, SYMBOLS, G2P, phone_ids, unpack_lexicon

MAX_CHARS = 200  # per piece: the time to speak grows faster than the length


def pieces(text):
    """Sentences, and long sentences cut at commas or spaces."""
    out = []
    for s in re.findall(r"[^.!?\n]+(?:[.!?]+(?=\s|$)|[.!?]+|\n|$)", text):
        s = s.strip()
        while len(s) > MAX_CHARS:
            cut = max(s.rfind(", ", 0, MAX_CHARS) + 1, 0) or s.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > 0 else MAX_CHARS
            out.append(s[:cut].strip())
            s = s[cut:].strip()
        if s:
            out.append(s)
    # "3.14" or "e.g." must stay in one piece: only split where a space follows the mark
    merged = []
    for s in out:
        if merged and merged[-1][-1] in ".!?" and not re.search(re.escape(merged[-1]) + r"\s", text):
            merged[-1] += s
        else:
            merged.append(s)
    return merged


class Unknown:
    """Collects the words the dictionary does not have, so the async net can read them before the real pass."""

    def __init__(self):
        self.words = []

    def predict(self, words):
        self.words += words
        return [""] * len(words)


class BrowserTTS:
    def __init__(self, lexicon, max_len, run):
        self.g2p, self.max_len, self.run = G2P(unpack_lexicon(lexicon), None), max_len, run
        self.rng = np.random.default_rng()

    async def read_word(self, w):
        x = np.array([[BOS] + [LET2ID[c] for c in w.lower() if c in LET2ID][: self.max_len] + [EOS]], np.int64)
        mem = (await self.run("g2p_encoder", {"x": x}))[0]
        y = [BOS]
        for _ in range(self.max_len):
            t = int((await self.run("g2p_decoder", {"y": np.array([y], np.int64), "mem": mem}))[0][0].argmax())
            if t in (EOS, PAD):
                break
            y.append(t)
        return "".join(SYMBOLS[t] for t in y[1:] if t > EOS)

    async def phonemize(self, text):
        self.g2p.net = unknown = Unknown()
        ph = self.g2p.phonemize(text)
        if unknown.words:
            for w in dict.fromkeys(unknown.words):
                self.g2p.cache[w] = await self.read_word(w) or None
            for w in [w for w in self.g2p.cache if "-" in w]:
                del self.g2p.cache[w]  # built from parts that were unknown a moment ago
            ph = self.g2p.phonemize(text)
        return ph

    async def say(self, text, spk=0, speed=1.0, noise=None):
        ph = await self.phonemize(text)
        if not re.search(r"\w", ph):
            return np.zeros(0, np.float32)
        ids, s = np.array([phone_ids(ph)], np.int64), np.array([spk], np.int64)
        h, log_dur = await self.run("tts_encoder", {"ids": ids, "spk": s})
        frames = np.clip(np.round(np.expm1(log_dur[0]) / speed), 1, 400).astype(np.intp)  # browsers are 32-bit, np.repeat refuses int64 there
        x, feat = B.expand(h[0], frames)
        harm, noise_p, hp = await self.run("tts_decoder", {"x": x[None], "feat": feat[None], "spk": s})
        if noise is None:
            noise = self.rng.standard_normal((x.shape[0] - 1) * B.HOP)
        return np.clip(B.head(harm[0], noise_p[0], hp[0, :, 0] + B.LF0_REF, noise), -1, 1).astype(np.float32)
