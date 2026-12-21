"""BHOLE TTS on ONNX Runtime + NumPy, no PyTorch.

    from bhole.onnx_tts import OnnxTTS
    tts = OnnxTTS("weights/tts_onnx")       # folder from tts_onnx.zip (tools/export_onnx_tts.py)
    wav = tts.say("Hello there.", spk=0)    # float32 numpy array, 24 kHz

The networks (G2P encoder/decoder, TTS encoder, TTS decoder) run as ONNX graphs. The parts between them are plain
NumPy: the G2P greedy loop, turning durations into frames, and the cepstral source-filter head (pulse train +
STFT-domain filtering), which mirror bhole/tts2.py exactly.
"""
import json
import math
import os

import numpy as np
import onnxruntime as ort

from .g2p import BOS, EOS, LET2ID, PAD, SYMBOLS, G2P, phone_ids, unpack_lexicon

SR, HOP = 24000, 256
LF0_REF = math.log(200.0)


def _session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


class OnnxG2PNet:
    """Out-of-vocabulary words -> phonemes, same greedy decoding as bhole.g2p.G2PNet.predict."""

    def __init__(self, enc, dec, max_len):
        self.enc, self.dec, self.max_len = enc, dec, max_len

    def predict(self, words):
        res = []
        for w in words:
            x = np.array([[BOS] + [LET2ID[c] for c in w.lower() if c in LET2ID][: self.max_len] + [EOS]], np.int64)
            mem = self.enc.run(None, {"x": x})[0]
            y = [BOS]
            for _ in range(self.max_len):
                t = int(self.dec.run(None, {"y": np.array([y], np.int64), "mem": mem})[0][0].argmax())
                if t in (EOS, PAD):
                    break
                y.append(t)
            res.append("".join(SYMBOLS[t] for t in y[1:] if t > EOS))
        return res


# ------------------------------------------------------------ DSP head (NumPy copy of bhole.tts2)
def _hann(n):
    return (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)  # periodic, like torch


def _stft(x, n_fft, hop, win):
    x = np.pad(x.astype(np.float32), n_fft // 2, mode="reflect")
    n = 1 + (len(x) - n_fft) // hop
    fr = np.lib.stride_tricks.as_strided(x, (n, n_fft), (x.strides[0] * hop, x.strides[0]))
    return np.fft.rfft(fr * win, axis=-1)  # (F, n_fft/2+1)


def _istft(X, n_fft, hop, win, length):
    fr = (np.fft.irfft(X, n_fft, axis=-1) * win).astype(np.float32)
    n, R = fr.shape[0], n_fft // hop  # hop divides n_fft: overlap-add as R shifted block sums
    y, wsum = np.zeros((n + R - 1, hop), np.float32), np.zeros((n + R - 1, hop), np.float32)
    fr, w2 = fr.reshape(n, R, hop), (win * win).reshape(R, hop)
    for r in range(R):
        y[r: r + n] += fr[:, r]
        wsum[r: r + n] += w2[r]
    y, wsum = y.reshape(-1), wsum.reshape(-1)
    y = y / np.where(wsum > 1e-11, wsum, 1.0)
    return y[n_fft // 2: n_fft // 2 + length]


def pulse_source(lf0, S, limit=0.47):
    """Per-frame log-Hz F0 (T,) -> band-limited pulse train (S,), always voiced (the release TTS pulses always)."""
    hz = np.clip(np.exp(lf0.astype(np.float64)), 50.0, 600.0)
    T = len(hz)
    hz_s = np.interp(np.linspace(0, T - 1, S + 1), np.arange(T), hz)[:S]
    theta = 2 * np.pi * np.mod(np.cumsum(hz_s / SR), 1.0)
    N = np.maximum(np.floor(limit * SR / hz_s), 1)
    den = 2 * np.sin(theta / 2)
    small = np.abs(den) < 1e-4
    pulse = np.where(small, N, np.sin((N + 0.5) * theta) / np.where(small, 1.0, den) - 0.5)
    return pulse * np.sqrt(2.0 / N)


def cepstrum_filter(src, cep_c, cep_a, gain, n_fft, hop):
    win = _hann(n_fft)
    X = _stft(src, n_fft, hop, win)
    Fn = X.shape[0]
    c = np.zeros((Fn, n_fft), np.float32)
    c[:, : cep_c.shape[-1]] = cep_c[:Fn]
    if cep_a is not None:
        c[:, n_fft - cep_a.shape[-1]:] = cep_a[:Fn, ::-1]
    logH = np.fft.rfft(c, axis=-1)
    mag = np.exp(np.clip(logH.real + gain[:Fn, None], -14.0, 6.0)).astype(np.float32)
    ph = logH.imag.astype(np.float32)
    H = (mag * np.cos(ph)) + 1j * (mag * np.sin(ph))
    return _istft(X * H.astype(np.complex64), n_fft, hop, win, len(src))


def head(harm, noise_p, lf0, noise, nc=80, na=16, ncep=32, sfft=512, nfft=256):
    """harm (T, 98), noise_p (T, 36), lf0 (T,) log Hz, noise (S,) white noise -> wave (S,)."""
    T = harm.shape[0]
    S = (T - 1) * HOP
    hs, ns = HOP // (sfft // 4), HOP // (nfft // 4)
    Fh, Fn = S // (sfft // 4) + 1, S // (nfft // 4) + 1
    rep = lambda a, k, F: np.repeat(a, k, axis=0)[:F]
    h = cepstrum_filter(pulse_source(lf0, S), rep(harm[:, :nc], hs, Fh), rep(harm[:, nc: nc + na], hs, Fh),
                        harm[:, -hs:].reshape(-1)[:Fh], sfft, sfft // 4)
    n = cepstrum_filter(noise, rep(noise_p[:, :ncep], ns, Fn), None, noise_p[:, -ns:].reshape(-1)[:Fn], nfft, nfft // 4)
    return (h + n).astype(np.float32)


def expand(h, frames):
    """Token states (N, d) + frames per token (N,) -> frame states (T, d) and frame features (T, 3)."""
    tok = np.repeat(np.arange(len(frames)), frames)
    start = np.cumsum(frames) - frames
    pos = (np.arange(len(tok)) - start[tok]) / np.maximum(frames[tok], 1)
    feat = np.stack([pos, 1 - pos, np.log1p(frames[tok]) / 4], -1).astype(np.float32)
    return h[tok], feat


class OnnxTTS:
    def __init__(self, folder, threads=4):
        j = lambda f: os.path.join(folder, f)
        meta = json.load(open(j("tts.json"), encoding="utf-8"))
        self.speakers = meta["speakers"]
        net = OnnxG2PNet(_session(j("g2p_encoder.onnx"), 1), _session(j("g2p_decoder.onnx"), 1), meta["g2p_max_len"])
        self.g2p = G2P(unpack_lexicon(open(j("lexicon.gz"), "rb").read()), net)
        self.enc, self.dec = _session(j("tts_encoder.onnx"), threads), _session(j("tts_decoder.onnx"), threads)
        self.rng = np.random.default_rng()

    def say(self, text, spk=0, speed=1.0, noise=None):
        ids = np.array([phone_ids(self.g2p.phonemize(text))], np.int64)
        s = np.array([spk], np.int64)
        h, log_dur = self.enc.run(None, {"ids": ids, "spk": s})
        frames = np.clip(np.round(np.expm1(log_dur[0]) / speed), 1, 400).astype(np.int64)
        x, feat = expand(h[0], frames)
        harm, noise_p, hp = self.dec.run(None, {"x": x[None], "feat": feat[None], "spk": s})
        S = (x.shape[0] - 1) * HOP
        if noise is None:
            noise = self.rng.standard_normal(S)
        return np.clip(head(harm[0], noise_p[0], hp[0, :, 0] + LF0_REF, noise), -1, 1)
