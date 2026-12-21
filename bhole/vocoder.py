"""Bhole-Voc: mel -> waveform by predicting the STFT (magnitude + phase) and inverting it.

The network runs at frame rate (one step per 256 samples), so there is no slow upsampling
stack — this is what makes it fast on CPU. Discriminators are only used for training.

Source-filter mode (sf=True): instead of inventing magnitude and phase, the network predicts per frame
F0, voicing and two spectral envelopes. A band-limited pulse train at that F0 (the "vocal cords") and
white noise (breath) are each shaped by their envelope in the STFT domain and summed. Phase comes from
the source, so harmonics stay coherent and pitch is exact; the network only has to learn the filter.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import TTS_HOP, TTS_NFFT, TTS_MELS
from .block import BholeStack


class BholeVoc(nn.Module):
    def __init__(self, n_mels=TTS_MELS, d=128, n=6, heads=4, window=32, dropout=0.0,
                 n_fft=TTS_NFFT, hop=TTS_HOP, loops=1, sf=False, sr=24000):
        super().__init__()
        self.config = dict(n_mels=n_mels, d=d, n=n, heads=heads, window=window, dropout=dropout,
                           n_fft=n_fft, hop=hop)
        if loops > 1:  # only stored when used, so older files keep loading unchanged
            self.config["loops"] = loops
        if sf:
            self.config["sf"] = True
        self.n_fft, self.hop, self.sf, self.sr = n_fft, hop, sf, sr
        self.inp = nn.Conv1d(n_mels, d, 7, padding=3)
        self.blocks = BholeStack(n, d, loops=loops, heads=heads, window=window, dropout=dropout)
        # plain: log-magnitude + phase per bin; sf: harmonic envelope + noise envelope per bin, log-F0, voicing
        self.out = nn.Linear(d, n_fft + 2 + (2 if sf else 0))
        with torch.no_grad():  # start quiet: initial magnitudes exp(-5) instead of ~1
            self.out.bias[: n_fft // 2 + 1].fill_(-5.0)
            if sf:
                self.out.bias[n_fft // 2 + 1: n_fft + 2].fill_(-5.0)
                self.out.bias[-2] = math.log(150.0)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, mel, f0=None, aux=False):
        """mel (B, T, n_mels) -> wave (B, (T-1)*hop).
        sf mode: f0 (B, T) log-Hz with 0 = unvoiced overrides the predicted F0 (teacher forcing);
        aux=True also returns (predicted log-F0, voicing logit), each (B, T)."""
        x = self.inp(((mel + 5.0) / 4.0).transpose(1, 2)).transpose(1, 2)  # log-mel is ~N(-5, 4)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        h = self.out(self.blocks(x, mask)).float()
        if self.sf:
            return self._sf(h, mel.shape[1], f0, aux)
        mag, phase = h.transpose(1, 2).chunk(2, dim=1)
        mag = mag.exp().clamp(max=1e2)
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        return torch.istft(spec, self.n_fft, self.hop, self.n_fft, self.window, center=True,
                           length=(mel.shape[1] - 1) * self.hop)

    def _sf(self, h, T, f0, aux):
        return sf_synth(h, T, f0, aux, self.n_fft, self.hop, self.window, self.sr)

    def _source(self, lf0, S):
        return harmonic_source(lf0, S, self.sr)


def harmonic_source(lf0, S, sr=24000):
    """log-F0 frames (B, T), 0 = unvoiced -> (band-limited pulse train, white noise), each (B, S)."""
    voiced = (lf0 > 0).float()
    hz = lf0.exp() * voiced
    # unvoiced frames take the utterance's mean voiced F0, so interpolation never sweeps down to 0 Hz
    mean = (hz.sum(1, keepdim=True) / voiced.sum(1, keepdim=True).clamp(min=1)).clamp(min=60.0)
    hz = torch.where(voiced > 0, hz, mean)
    up = lambda z: F.interpolate(z[:, None], size=S + 1, mode="linear", align_corners=True)[:, 0, :S]
    hz_s, v_s = up(hz), up(voiced)
    cyc = torch.cumsum(hz_s.double() / sr, dim=1)
    cyc = cyc + torch.rand(cyc.shape[0], 1, device=cyc.device, dtype=cyc.dtype)  # random start phase
    theta = (2 * math.pi * torch.frac(cyc)).float()
    N = torch.floor(0.5 * sr / hz_s * 0.95).clamp(min=1)      # harmonics below ~Nyquist
    # sum_{k=1..N} cos(k theta) = sin((N + 1/2) theta) / (2 sin(theta / 2)) - 1/2
    den = 2 * torch.sin(theta / 2)
    small = den.abs() < 1e-4
    pulse = torch.where(small, N, torch.sin((N + 0.5) * theta) / torch.where(small, torch.ones_like(den), den) - 0.5)
    return pulse * v_s, torch.randn_like(hz_s)


def sf_out_init(out: nn.Linear, n_fft: int) -> None:
    """Head layer giving [harmonic envelope | noise envelope | log-F0 | voicing]: start quiet, at 150 Hz."""
    with torch.no_grad():
        out.bias[: n_fft + 2].fill_(-5.0)
        out.bias[-2] = math.log(150.0)


def sf_synth(h, T, f0, aux, n_fft, hop, window, sr):
    """Head output h (B, T, n_fft + 4) -> wave (B, (T-1)*hop): pulse train and noise, each shaped by its
    envelope in the STFT domain. f0 (B, T) log-Hz (0 = unvoiced) overrides the predicted F0."""
    nb = n_fft // 2 + 1
    env_h = h[..., :nb].clamp(max=4.6).exp().transpose(1, 2)        # (B, bins, T)
    env_n = h[..., nb: 2 * nb].clamp(max=4.6).exp().transpose(1, 2)
    lf0_hat, v_logit = h[..., -2], h[..., -1]
    if f0 is None:
        f0 = torch.where(v_logit > 0, lf0_hat, torch.zeros_like(lf0_hat))
    S = (T - 1) * hop
    with torch.no_grad():
        src_h, src_n = harmonic_source(f0.detach().float(), S, sr)
        stft = lambda w: torch.stft(w, n_fft, hop, n_fft, window, center=True, return_complex=True)
        Sh, Sn = stft(src_h), stft(src_n)
    wave = torch.istft(Sh * env_h + Sn * env_n, n_fft, hop, n_fft, window, center=True, length=S)
    return (wave, lf0_hat, v_logit) if aux else wave


class SourceFilterHead(nn.Module):
    """Built-in waveform head of the one-model TTS: decoder hidden frames (B, T, d_in) -> wave (B, (T-1)*hop).
    A small Bhole stack, run `loops` times with shared weights, predicts per frame the harmonic and noise
    envelopes, log-F0 and voicing; sf_synth turns them into audio."""

    def __init__(self, d_in, d=128, n=3, loops=3, heads=4, window=32, cond_dim=0, n_fft=TTS_NFFT, hop=TTS_HOP, sr=24000):
        super().__init__()
        self.n_fft, self.hop, self.sr = n_fft, hop, sr
        self.inp = nn.Linear(d_in, d)
        self.blocks = BholeStack(n, d, loops=loops, heads=heads, window=window, dropout=0.0, cond_dim=cond_dim)
        self.out = nn.Linear(d, n_fft + 4)
        sf_out_init(self.out, n_fft)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, x, mask, c=None, f0=None, aux=False):
        h = self.out(self.blocks(self.inp(x), mask, c)).float()
        return sf_synth(h, x.shape[1], f0, aux, self.n_fft, self.hop, self.window, self.sr)


# ------------------------------------------------------------------ discriminators
class _PeriodDisc(nn.Module):
    def __init__(self, period, ch=(16, 64, 256, 256)):
        super().__init__()
        self.period = period
        layers, c_in = [], 1
        for i, c in enumerate(ch):
            layers.append(nn.Conv2d(c_in, c, (5, 1), (3 if i < len(ch) - 1 else 1, 1), (2, 0)))
            c_in = c
        self.layers = nn.ModuleList(layers)
        self.post = nn.Conv2d(c_in, 1, (3, 1), 1, (1, 0))

    def forward(self, x):
        B, S = x.shape
        if S % self.period:
            x = F.pad(x, (0, self.period - S % self.period), mode="reflect")
        x = x.view(B, 1, -1, self.period)
        fmaps = []
        for l in self.layers:
            x = F.leaky_relu(l(x), 0.1)
            fmaps.append(x)
        x = self.post(x)
        fmaps.append(x)
        return x.flatten(1), fmaps


class _ResDisc(nn.Module):
    def __init__(self, n_fft, ch=32):
        super().__init__()
        self.n_fft = n_fft
        self.layers = nn.ModuleList([
            nn.Conv2d(1, ch, (3, 9), padding=(1, 4)),
            nn.Conv2d(ch, ch, (3, 9), (1, 2), (1, 4)),
            nn.Conv2d(ch, ch, (3, 9), (1, 2), (1, 4)),
            nn.Conv2d(ch, ch, (3, 3), padding=(1, 1))])
        self.post = nn.Conv2d(ch, 1, (3, 3), padding=(1, 1))

    def forward(self, x):
        spec = torch.stft(x, self.n_fft, self.n_fft // 4, window=torch.hann_window(self.n_fft, device=x.device),
                          return_complex=True).abs()
        x = spec.transpose(1, 2).unsqueeze(1)  # (B, 1, frames, bins)
        fmaps = []
        for l in self.layers:
            x = F.leaky_relu(l(x), 0.1)
            fmaps.append(x)
        x = self.post(x)
        fmaps.append(x)
        return x.flatten(1), fmaps


class _Multi(nn.Module):
    def forward(self, wav):
        outs = [d(wav) for d in self.discs]
        return [o[0] for o in outs], [o[1] for o in outs]


class MultiPeriodDisc(_Multi):
    def __init__(self, periods=(2, 3, 5, 7, 11), ch=(16, 64, 256, 256)):
        super().__init__()
        self.discs = nn.ModuleList(_PeriodDisc(p, tuple(ch)) for p in periods)


class MultiResDisc(_Multi):
    def __init__(self, ffts=(512, 1024, 2048), ch=32):
        super().__init__()
        self.discs = nn.ModuleList(_ResDisc(n, ch) for n in ffts)


# ------------------------------------------------------------------ losses
def mrstft_loss(y_hat, y, ffts=(512, 1024, 2048)):
    """Multi-resolution STFT loss: spectral convergence + log-magnitude L1."""
    total = 0.0
    for n in ffts:
        w = torch.hann_window(n, device=y.device)
        S_hat = torch.stft(y_hat.float(), n, n // 4, window=w, return_complex=True).abs().clamp(min=1e-5)
        S = torch.stft(y.float(), n, n // 4, window=w, return_complex=True).abs().clamp(min=1e-5)
        sc = torch.linalg.norm(S - S_hat) / torch.linalg.norm(S).clamp(min=1e-5)
        total = total + sc + F.l1_loss(S_hat.log(), S.log())
    return total / len(ffts)


def disc_loss(real_logits, fake_logits):
    return sum(((1 - r) ** 2).mean() + (f ** 2).mean() for r, f in zip(real_logits, fake_logits))


def gen_adv_loss(fake_logits):
    return sum(((1 - f) ** 2).mean() for f in fake_logits)


def feat_match_loss(real_fmaps, fake_fmaps):
    return sum(F.l1_loss(f, r.detach()) for rs, fs in zip(real_fmaps, fake_fmaps) for r, f in zip(rs, fs))
