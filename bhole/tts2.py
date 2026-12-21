"""BholeTTS2: one model, phonemes in, 24 kHz waveform out. No vocoder, no mel in between.

    phonemes -> encoder (looped Bhole blocks) -> durations -> frames
             -> prosody stack -> per frame log-F0, voicing, energy
             -> decoder (looped Bhole blocks, conditioned on the hard prosody)
             -> cepstral source-filter head -> waveform

The head (after tiny-voca by n4ze3m, Apache-2.0) has almost no parameters and no neural upsampler:
* harmonic branch: a band-limited pulse train at the predicted F0, filtered in the STFT domain (fft 512, hop 128)
  by a complex-cepstrum filter per half-frame: 80 causal (minimum-phase) + 16 anticausal (maximum-phase,
  glottal-pulse shape) coefficients plus a gain, so the filter sets both magnitude and phase;
* noise branch: white noise through a 32-coefficient minimum-phase cepstrum filter (fft 256, hop 64, 4 gains/frame).
Frame rate: hop 256 at 24 kHz (93.75 Hz), the same frames as bhole.audio.TTSMel and bhole.audio.pitch.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import TTS_HOP, TTS_SR
import torch.utils.checkpoint

from .block import BholeBlock, BholeStack, RMSNorm
from .g2p import SYMBOLS

LF0_REF = math.log(200.0)  # prosody pitch channel = log(F0 / 200 Hz)
E_MEAN, E_SCALE = -4.0, 2.0  # energy channel = (log frame RMS - E_MEAN) / E_SCALE
MEL_MEAN, MEL_SCALE = -5.0, 5.0  # auxiliary mel head target = (log mel - MEL_MEAN) / MEL_SCALE


def frame_energy(wav: torch.Tensor, hop=TTS_HOP, frame=1024) -> torch.Tensor:
    """(B, S) -> normalised log RMS per frame (B, S // hop + 1), frames centred like TTSMel."""
    x = F.pad(wav.float(), (frame // 2, frame // 2)).unfold(-1, frame, hop)[:, : wav.shape[-1] // hop + 1]
    return (torch.log(x.pow(2).mean(-1).sqrt() + 1e-5) - E_MEAN) / E_SCALE


def pulse_source(lf0, voiced, S, sr=TTS_SR, limit=0.47, random_phase=True):
    """Per-frame log-Hz F0 and voicing (B, T) -> band-limited pulse train (B, S) with RMS ~1 where voiced.
    Unvoiced frames keep the utterance's mean voiced F0 so the phase never sweeps through 0 Hz."""
    v = voiced.float()
    hz = lf0.exp().clamp(50.0, 600.0)
    mean = (hz * v).sum(1, keepdim=True) / v.sum(1, keepdim=True).clamp(min=1)
    mean = torch.where(v.sum(1, keepdim=True) > 0, mean, torch.full_like(mean, 150.0))
    hz = torch.where(v > 0, hz, mean)
    up = lambda z: F.interpolate(z[:, None], size=S + 1, mode="linear", align_corners=True)[:, 0, :S]
    hz_s, v_s = up(hz), up(v)
    cyc = torch.cumsum(hz_s.double() / sr, dim=1)
    if random_phase:
        cyc = cyc + torch.rand(cyc.shape[0], 1, device=cyc.device, dtype=cyc.dtype)
    theta = (2 * math.pi * torch.frac(cyc)).float()
    N = torch.floor(limit * sr / hz_s).clamp(min=1)
    den = 2 * torch.sin(theta / 2)
    small = den.abs() < 1e-4
    pulse = torch.where(small, N, torch.sin((N + 0.5) * theta) / torch.where(small, torch.ones_like(den), den) - 0.5)
    return pulse * torch.sqrt(2.0 / N) * v_s


def cepstrum_filter(src, cep_c, cep_a, gain, n_fft, hop):
    """Filter src (B, S) frame by frame in the STFT domain. cep_c (B, F, nc) causal cepstrum, cep_a (B, F, na)
    anticausal (or None), gain (B, F) log gain, F = S // hop + 1 STFT frames. Returns (B, S)."""
    B, S = src.shape
    win = torch.hann_window(n_fft, device=src.device)
    X = torch.stft(src, n_fft, hop, n_fft, win, center=True, return_complex=True)  # (B, n_fft/2+1, F)
    Fn = X.shape[-1]
    c = torch.zeros(B, Fn, n_fft, device=src.device)
    nc = cep_c.shape[-1]
    c[..., :nc] = cep_c[:, :Fn]
    if cep_a is not None:
        c[..., n_fft - cep_a.shape[-1]:] = cep_a[:, :Fn].flip(-1)
    logH = torch.fft.rfft(c, dim=-1)  # (B, F, n_fft/2+1) complex
    logH = torch.complex((logH.real + gain[:, :Fn, None]).clamp(-14.0, 6.0), logH.imag)
    Y = X * torch.exp(logH).transpose(1, 2)
    return torch.istft(Y, n_fft, hop, n_fft, win, center=True, length=S)


class CepstralHead(nn.Module):
    """Decoder frames (B, T, d) + F0/voicing (B, T) -> waveform (B, (T - 1) * 256)."""

    def __init__(self, d, cep_causal=80, cep_anti=16, noise_cep=32, synth_fft=512, noise_fft=256):
        super().__init__()
        self.nc, self.na, self.nn = cep_causal, cep_anti, noise_cep
        self.sfft, self.nfft = synth_fft, noise_fft
        self.h_steps, self.n_steps = TTS_HOP // (synth_fft // 4), TTS_HOP // (noise_fft // 4)  # 2 and 4 gains/frame
        self.harm = nn.Linear(d, cep_causal + cep_anti + self.h_steps)
        self.noise = nn.Linear(d, noise_cep + self.n_steps)
        for lin, prior, k in ((self.harm, -1.5, self.h_steps), (self.noise, -2.5, self.n_steps)):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
            with torch.no_grad():
                lin.bias[-k:] = prior  # start quiet and spectrally flat

    @staticmethod
    def _sub(x, k, Fn):
        """Per-frame values (B, T, ...) -> per sub-frame (B, Fn, ...), k sub-frames per frame (Fn <= k * T)."""
        return x.repeat_interleave(k, dim=1)[:, :Fn]

    def forward(self, h, lf0, voiced, random_phase=True):
        h = h.float()
        B, T, _ = h.shape
        S = (T - 1) * TTS_HOP
        hp, npar = self.harm(h), self.noise(h)
        src = pulse_source(lf0.float(), voiced, S, random_phase=random_phase)
        Fh = S // (self.sfft // 4) + 1
        cep_c = self._sub(hp[..., : self.nc], self.h_steps, Fh)
        cep_a = self._sub(hp[..., self.nc: self.nc + self.na], self.h_steps, Fh)
        gain_h = hp[..., -self.h_steps:].reshape(B, T * self.h_steps)[:, :Fh]
        harm = cepstrum_filter(src, cep_c, cep_a, gain_h, self.sfft, self.sfft // 4)
        Fn = S // (self.nfft // 4) + 1
        ncep = self._sub(npar[..., : self.nn], self.n_steps, Fn)
        gain_n = npar[..., -self.n_steps:].reshape(B, T * self.n_steps)[:, :Fn]
        noise = cepstrum_filter(torch.randn(B, S, device=h.device), ncep, None, gain_n, self.nfft, self.nfft // 4)
        return harm + noise


class DurationPredictor(nn.Module):
    def __init__(self, d, ch=128):
        super().__init__()
        self.c1, self.c2 = nn.Conv1d(d, ch, 3, padding=1), nn.Conv1d(ch, ch, 3, padding=1)
        self.n1, self.n2 = nn.LayerNorm(ch), nn.LayerNorm(ch)
        self.out = nn.Linear(ch, 1)

    def forward(self, x, mask):
        x = x.masked_fill(~mask[..., None], 0.0)
        x = F.gelu(self.n1(self.c1(x.transpose(1, 2)).transpose(1, 2)))
        x = F.gelu(self.n2(self.c2(x.masked_fill(~mask[..., None], 0.0).transpose(1, 2)).transpose(1, 2)))
        return self.out(x)[..., 0]  # log1p(frames)


def _mask(lens, T):
    return torch.arange(T, device=lens.device)[None] < lens[:, None]


def expand(x, dur):
    """Token states (B, N, d) and integer frames per token (B, N) -> frames (B, T, d), frame features (B, T, 3),
    frame lengths (B,). Features: position inside the token, 1 - that, log1p(token length) / 4."""
    B, N, d = x.shape
    lens = dur.sum(1)
    T = max(int(lens.max()), 1)
    idx = torch.zeros(B, T, dtype=torch.long, device=x.device)
    feat = torch.zeros(B, T, 3, device=x.device)
    for b in range(B):
        db = dur[b]
        tok = torch.repeat_interleave(torch.arange(N, device=x.device), db)
        L = tok.numel()
        idx[b, :L] = tok
        start = torch.cumsum(db, 0) - db
        pos = (torch.arange(L, device=x.device) - start[tok]).float() / db[tok].clamp(min=1).float()
        feat[b, :L, 0], feat[b, :L, 1] = pos, 1 - pos
        feat[b, :L, 2] = torch.log1p(db[tok].float()) / 4
    out = x.gather(1, idx[..., None].expand(B, T, d))
    m = _mask(lens, T)
    return out * m[..., None], feat * m[..., None], lens


class AdaptiveStack(nn.Module):
    """BholeStack with adaptive depth (ideas from looped / recurrent-depth LLMs: Huginn, Mixture-of-Recursions).
    * A learned "which loop am I on" vector is added before each pass of the shared blocks.
    * Training runs a random number of loops (set per step by the trainer), so every depth gives usable output.
    * Inference with exit_tol > 0: a frame whose state changed by less than exit_tol (relative) in a loop is frozen
      (it still serves as context for its neighbours); the loop stops once every frame is frozen.
    `last_loops` = average loops per real frame in the last call (inference only)."""

    def __init__(self, n, d, loops, **kw):
        super().__init__()
        self.loops = loops
        self.blocks = nn.ModuleList(BholeBlock(d, **kw) for _ in range(n))
        self.norm = RMSNorm(d, kw.get("cond_dim", 0))
        self.loop_emb = nn.Parameter(torch.zeros(loops, d))
        self.grad_ckpt, self.last_loops = False, float(loops)

    def _pass(self, x, mask, c):
        for b in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = torch.utils.checkpoint.checkpoint(b, x, mask, c, use_reentrant=False)
            else:
                x = b(x, mask, c)
        return x

    def forward(self, x, mask, c=None, depth=None, exit_tol=0.0, min_loops=1):
        depth = min(depth or self.loops, self.loops)
        active, work = mask.clone(), 0.0
        n_real = mask.sum().clamp(min=1).float()
        for i in range(depth):
            work += float(active.sum() / n_real)
            x_new = self._pass(x + self.loop_emb[i], mask, c)
            if exit_tol > 0 and not self.training:
                delta = (x_new - x).float().norm(dim=-1) / x.float().norm(dim=-1).clamp(min=1e-6)
                x = torch.where(active[..., None], x_new, x)
                if i + 1 >= min_loops:
                    active = active & (delta > exit_tol)
                if not bool(active.any()):
                    break
            else:
                x = x_new
        self.last_loops = work
        return self.norm(x, c)


class BholeTTS2(nn.Module):
    def __init__(self, n_speakers, d=192, enc=3, enc_loops=2, pros=2, dec=4, dec_loops=2, cond=32, heads=4,
                 tok_window=32, frame_window=64, dropout=0.1, adaptive=False,
                 pulse_always=False):
        super().__init__()
        self.config = dict(n_speakers=n_speakers, d=d, enc=enc, enc_loops=enc_loops, pros=pros, dec=dec,
                           dec_loops=dec_loops, cond=cond, heads=heads, tok_window=tok_window,
                           frame_window=frame_window, dropout=dropout, adaptive=adaptive,
                           pulse_always=pulse_always)
        self.pulse_always = pulse_always  # tiny-voca: pulses never gated by voicing; the filters learn to mute them
        Stack = AdaptiveStack if adaptive else BholeStack
        self.tok = nn.Embedding(len(SYMBOLS), d)
        self.spk_tok, self.spk_frame = nn.Embedding(n_speakers, d), nn.Embedding(n_speakers, d)
        self.spk_c = nn.Embedding(n_speakers, cond)
        self.encoder = Stack(enc, d, enc_loops, heads=heads, window=tok_window, dropout=dropout)
        self.dur = DurationPredictor(d)
        self.frame_pos = nn.Linear(3, d)
        self.prosody = BholeStack(pros, d, 1, heads=heads, window=frame_window, dropout=dropout, cond_dim=cond)
        self.pros_out = nn.Linear(d, 3)  # log(F0/200), voicing logit, energy
        self.pros_in = nn.Linear(3, d)
        self.decoder = Stack(dec, d, dec_loops, heads=heads, window=frame_window, dropout=dropout, cond_dim=cond)
        self.mel_head = nn.Linear(d, 100)  # training-only auxiliary target
        self.head = CepstralHead(d)

    def _deep(self, stack, x, m, c, depth, exit_tol):
        if isinstance(stack, AdaptiveStack):
            return stack(x, m, c, depth=depth, exit_tol=exit_tol)
        return stack(x, m, c)

    def encode(self, ids, ids_lens, spk, depth=None, exit_tol=0.0):
        m = _mask(ids_lens, ids.shape[1])
        h = self._deep(self.encoder, self.tok(ids) + self.spk_tok(spk)[:, None], m, None, depth, exit_tol)
        return h, m

    def _src_voicing(self, hp):
        return torch.ones_like(hp[..., 1]) if self.pulse_always else hp[..., 1]

    @staticmethod
    def hard(p):
        """Raw prosody (B, T, 3) -> what the decoder and source see: clamped pitch, 0/1 voicing, clamped energy."""
        return torch.stack([p[..., 0].clamp(-2.0, 1.5), (p[..., 1] > 0).float(), p[..., 2].clamp(-4.5, 3.0)], -1)

    def frames(self, h, dur, spk, c, pros_target=None, tf=None, depth=None, exit_tol=0.0):
        """Token states + integer durations -> decoder output and everything the losses need."""
        x, feat, lens = expand(h, dur)
        m = _mask(lens, x.shape[1])
        x = x + self.frame_pos(feat) + self.spk_frame(spk)[:, None]
        ph = self.prosody(x, m, c)
        p = self.pros_out(ph.float())
        hp = self.hard(p).detach()  # the decoder reads its prosody, but waveform losses must not move it
        if pros_target is not None and tf is not None:  # teacher forcing per utterance
            hp = torch.where(tf[:, None, None], pros_target, hp)
        y = self._deep(self.decoder, ph + self.pros_in(hp), m, c, depth, exit_tol)
        return y, p, hp, m, lens

    def forward(self, ids, ids_lens, spk, dur, pros_target, tf, depth=None):
        h, tm = self.encode(ids, ids_lens, spk, depth)
        log_dur = self.dur(h, tm)
        c = self.spk_c(spk)
        y, p, hp, m, lens = self.frames(h, dur, spk, c, pros_target, tf, depth)
        wave = self.head(y, hp[..., 0] + LF0_REF, self._src_voicing(hp))
        return {"wave": wave, "log_dur": log_dur, "tok_mask": tm, "pros": p, "frame_mask": m, "lens": lens,
                "mel": self.mel_head(y.float())}

    @torch.no_grad()
    def synthesize(self, ids, spk: int, speed: float = 1.0, exit_tol: float = 0.0):
        """ids (1, N) -> wave (1, S). exit_tol > 0: adaptive depth (frames stop looping once they settle)."""
        dev = ids.device
        spk_t = torch.tensor([spk], device=dev)
        h, tm = self.encode(ids, torch.tensor([ids.shape[1]], device=dev), spk_t, None, exit_tol)
        frames = torch.round(torch.expm1(self.dur(h, tm)) / speed).clamp(1, 400).long()
        y, p, hp, m, lens = self.frames(h, frames, spk_t, self.spk_c(spk_t), exit_tol=exit_tol)
        return self.head(y, hp[..., 0] + LF0_REF, self._src_voicing(hp), random_phase=False)


# ------------------------------------------------------------ one file: model + phonemizer + speakers
def pack2(model_path, g2p_path, speakers, out_path) -> None:
    g = torch.load(g2p_path, map_location="cpu", weights_only=False)
    torch.save({"kind": "bhole-tts2", "acoustic": torch.load(model_path, map_location="cpu", weights_only=True),
                "g2p": {"lexicon": g["lexicon"], "net": g["net"]}, "speakers": speakers}, out_path)


class Speaker:
    """Loaded BholeTTS2 file: say(text, spk) -> 24 kHz wave."""

    def __init__(self, ck, device="cpu"):
        from .g2p import build_g2p

        a = ck["acoustic"]
        self.model = BholeTTS2(**a["config"])
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in a["model"].items()})
        self.model.to(device).eval()
        self.g2p, self.speakers, self.device = build_g2p(ck["g2p"], device), ck["speakers"], device

    @torch.no_grad()
    def say(self, text: str, spk: int, speed: float = 1.0, exit_tol: float = 0.0) -> torch.Tensor:
        from .g2p import phone_ids

        ids = torch.tensor([phone_ids(self.g2p.phonemize(text))], device=self.device)
        return self.model.synthesize(ids, spk, speed, exit_tol)[0].clamp(-1, 1).cpu()
