"""Bhole-TTS acoustic model: characters + speaker -> mel (non-autoregressive).

    chars ─► embed ─► Bhole encoder ─► duration predictor ┐
                          │           └► pitch predictor ─► + pitch embedding
                          └──────────────────────────────── ► length regulator (repeat each char)
                                                               ─► Bhole decoder ─► Linear ─► mel
    speaker id ─► speaker table ─► c  (conditions every Bhole block and both predictors)

With head={...} it is one text -> waveform model: a looped source-filter head (vocoder.SourceFilterHead)
reads the decoder's hidden frames and makes 24 kHz audio directly; the mel Linear stays as a training aid.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .block import BholeStack
from .text import VOCAB, encode
from .verbalize import verbalize

SPACE = 1


def text_to_ids(text: str) -> list[int]:
    """Spoken-form, normalised characters wrapped in a space on each side (absorbs edge silence)."""
    ids = encode(verbalize(text))
    if not ids:
        raise ValueError(f"no speakable characters in {text!r}")
    return [SPACE] + ids + [SPACE]


def length_regulate(x, dur):
    """x (B, N, d), dur (B, N) ints -> (B, sum(dur), d) with each row repeated, and lengths."""
    lens = dur.sum(1)
    out = x.new_zeros(x.shape[0], int(lens.max().clamp(min=1)), x.shape[2])
    for b in range(x.shape[0]):
        y = torch.repeat_interleave(x[b], dur[b].clamp(min=0), dim=0)
        out[b, : y.shape[0]] = y
    return out, lens


class Predictor(nn.Module):
    """Two conv layers -> one value per character (log-duration or log-F0)."""

    def __init__(self, d, spk_dim, dropout=0.1):
        super().__init__()
        self.spk = nn.Linear(spk_dim, d)
        self.c1, self.c2 = nn.Conv1d(d, d, 3, padding=1), nn.Conv1d(d, d, 3, padding=1)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, 1)

    def forward(self, x, mask, c):
        x = (x + self.spk(c)[:, None]).masked_fill(~mask[..., None], 0)
        x = self.drop(self.n1(F.relu(self.c1(x.transpose(1, 2)).transpose(1, 2))))
        x = self.drop(self.n2(F.relu(self.c2(x.transpose(1, 2)).transpose(1, 2))))
        return self.out(x).squeeze(-1).masked_fill(~mask, 0)


def _mask(lens, T):
    return torch.arange(T, device=lens.device)[None] < lens[:, None]


class BholeTTS(nn.Module):
    def __init__(self, n_speakers, d=160, enc=4, dec=6, spk_dim=128, n_mels=100, heads=4,
                 window=32, dropout=0.1, pitch_dropout=None, loops=1, head=None):
        super().__init__()
        self.config = dict(n_speakers=n_speakers, d=d, enc=enc, dec=dec, spk_dim=spk_dim,
                           n_mels=n_mels, heads=heads, window=window, dropout=dropout)
        # optional extras are only stored when used, so configs of existing models stay unchanged
        if pitch_dropout is not None:  # the pitch predictor overfits at the shared dropout
            self.config["pitch_dropout"] = pitch_dropout
        if loops != 1:  # encoder and decoder each run `loops` times with shared weights
            self.config["loops"] = loops
        self.embed = nn.Embedding(len(VOCAB), d)
        self.speakers = nn.Embedding(n_speakers, spk_dim)
        kw = dict(heads=heads, window=window, dropout=dropout, cond_dim=spk_dim, loops=loops)
        self.encoder = BholeStack(enc, d, **kw)
        self.dur_pred = Predictor(d, spk_dim, dropout)
        self.pitch_pred = Predictor(d, spk_dim, dropout if pitch_dropout is None else pitch_dropout)
        self.pitch_embed = nn.Conv1d(1, d, 3, padding=1)
        self.decoder = BholeStack(dec, d, **kw)
        self.out = nn.Linear(d, n_mels)
        self.head = None
        if head:  # built-in waveform head: one model, no separate vocoder
            from .vocoder import SourceFilterHead
            self.config["head"] = dict(head)
            self.head = SourceFilterHead(d, cond_dim=spk_dim, heads=heads, window=window, **head)

    def _encode(self, ids, ids_lens, spk):
        c = self.speakers(spk)
        mask = _mask(ids_lens, ids.shape[1])
        return self.encoder(self.embed(ids), mask, c), mask, c

    def _decode(self, h, pitch, dur, c):
        h = h + self.pitch_embed(pitch[:, None]).transpose(1, 2)
        y, mel_lens = length_regulate(h, dur)
        y = self.decoder(y, _mask(mel_lens, y.shape[1]), c)
        self._hidden = y  # decoder frames, read by the waveform head
        return self.out(y), mel_lens

    def forward(self, ids, ids_lens, spk, dur, pitch):
        """Training pass with ground-truth durations and pitch."""
        h, mask, c = self._encode(ids, ids_lens, spk)
        log_dur, pitch_hat = self.dur_pred(h, mask, c), self.pitch_pred(h, mask, c)
        mel, mel_lens = self._decode(h, pitch.masked_fill(~mask, 0), dur.masked_fill(~mask, 0), c)
        return {"mel": mel, "mel_lens": mel_lens, "log_dur_pred": log_dur, "pitch_pred": pitch_hat,
                "ids_mask": mask, "hidden": self._hidden, "c": c}

    def wave_from_hidden(self, hidden, c, f0=None, aux=False):
        """Decoder frames (B, T, d) -> wave (B, (T-1)*hop) through the built-in head."""
        mask = torch.ones(hidden.shape[:2], dtype=torch.bool, device=hidden.device)
        return self.head(hidden, mask, c, f0=f0, aux=aux)

    @torch.no_grad()
    def synthesize(self, ids, spk: int, speed: float = 1.0):
        """ids (1, N) -> mel (1, T, n_mels). speed > 1 talks faster."""
        n = self.config["n_speakers"]
        if not 0 <= int(spk) < n:
            raise ValueError(f"unknown speaker {spk}; valid ids are 0..{n - 1}")
        lens = torch.tensor([ids.shape[1]], device=ids.device)
        h, mask, c = self._encode(ids, lens, torch.tensor([int(spk)], device=ids.device))
        dur = ((self.dur_pred(h, mask, c).exp() - 1) / speed).round().clamp(min=1).long()
        mel, _ = self._decode(h, self.pitch_pred(h, mask, c), dur, c)
        return mel

    @torch.no_grad()
    def synthesize_wave(self, ids, spk: int, speed: float = 1.0):
        """One-model path: ids (1, N) -> 24 kHz wave (1, S). Needs the built-in head."""
        self.synthesize(ids, spk, speed)
        return self.wave_from_hidden(self._hidden, self.speakers(torch.tensor([int(spk)], device=ids.device)))


def tts_loss(out, batch):
    """L1 mel (masked) + MSE log-duration + MSE pitch."""
    T = min(out["mel"].shape[1], batch["mel"].shape[1])
    mmask = _mask(batch["mel_lens"].to(out["mel"].device), T)[..., None]
    mel = ((out["mel"][:, :T] - batch["mel"][:, :T]).abs() * mmask).sum() / (mmask.sum() * out["mel"].shape[-1])
    imask = out["ids_mask"]
    dur = ((out["log_dur_pred"] - torch.log1p(batch["dur"].float())) ** 2)[imask].mean()
    pitch = ((out["pitch_pred"] - batch["pitch"]) ** 2)[imask].mean()
    return mel + dur + pitch, {"mel": mel.item(), "dur": dur.item(), "pitch": pitch.item()}


# ------------------------------------------------------------ packed model (acoustic + vocoder + speakers)
def pack(acoustic_path, vocoder_path, speakers_path, out_path) -> None:
    import json

    with open(speakers_path, encoding="utf-8") as f:
        speakers = json.load(f)
    torch.save({"kind": "bhole-tts",
                "acoustic": torch.load(acoustic_path, map_location="cpu", weights_only=True),
                "vocoder": torch.load(vocoder_path, map_location="cpu", weights_only=True) if vocoder_path else None,
                "speakers": speakers}, out_path)


def _restore(cls, ck, *args):
    m = cls(*args, **ck["config"]) if args else cls(**ck["config"])
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    return m.eval()


def load_tts(path, device="cpu"):
    """-> (acoustic BholeTTS, BholeVoc or None for a one-model file with a built-in head, speakers list)."""
    from .vocoder import BholeVoc

    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("kind") == "bhole-tts2":  # one model with a built-in waveform head and its own G2P
        from .tts2 import Speaker
        return Speaker(ck, device), None, ck["speakers"]
    voc =_restore(BholeVoc, ck["vocoder"]).to(device) if ck.get("vocoder") else None
    return _restore(BholeTTS, ck["acoustic"]).to(device), voc, ck["speakers"]


@torch.no_grad()
def speak(acoustic, voc, text: str, spk: int, speed: float = 1.0, device="cpu") -> torch.Tensor:
    """text -> 24 kHz waveform (1-D tensor)."""
    if hasattr(acoustic, "say"):  # bhole-tts2 Speaker
        return acoustic.say(text, spk, speed)
    ids =torch.tensor([text_to_ids(text)], device=device)
    if voc is None:
        return acoustic.synthesize_wave(ids, spk, speed)[0].clamp(-1, 1).cpu()
    mel = acoustic.synthesize(ids, spk, speed)
    return voc(mel)[0].clamp(-1, 1).cpu()
