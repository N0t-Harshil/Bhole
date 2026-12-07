"""Bhole-Voc: mel -> waveform by predicting the STFT (magnitude + phase) and inverting it.

The network runs at frame rate (one step per 256 samples), so there is no slow upsampling
stack — this is what makes it fast on CPU. Discriminators are only used for training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .audio import TTS_HOP, TTS_NFFT, TTS_MELS
from .block import BholeStack


class BholeVoc(nn.Module):
    def __init__(self, n_mels=TTS_MELS, d=128, n=6, heads=4, window=32, dropout=0.0,
                 n_fft=TTS_NFFT, hop=TTS_HOP):
        super().__init__()
        self.config = dict(n_mels=n_mels, d=d, n=n, heads=heads, window=window, dropout=dropout,
                           n_fft=n_fft, hop=hop)
        self.n_fft, self.hop = n_fft, hop
        self.inp = nn.Conv1d(n_mels, d, 7, padding=3)
        self.blocks = BholeStack(n, d, heads=heads, window=window, dropout=dropout)
        self.out = nn.Linear(d, n_fft + 2)  # log-magnitude and phase for n_fft//2+1 bins
        with torch.no_grad():  # start quiet: initial magnitudes exp(-5) instead of ~1
            self.out.bias[: n_fft // 2 + 1].fill_(-5.0)
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def forward(self, mel):
        """mel (B, T, n_mels) -> wave (B, (T-1)*hop)."""
        x = self.inp(((mel + 5.0) / 4.0).transpose(1, 2)).transpose(1, 2)  # log-mel is ~N(-5, 4)
        mask = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        mag, phase = self.out(self.blocks(x, mask)).float().transpose(1, 2).chunk(2, dim=1)
        mag = mag.exp().clamp(max=1e2)
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        return torch.istft(spec, self.n_fft, self.hop, self.n_fft, self.window, center=True,
                           length=(mel.shape[1] - 1) * self.hop)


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
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()
        self.discs = nn.ModuleList(_PeriodDisc(p) for p in periods)


class MultiResDisc(_Multi):
    def __init__(self, ffts=(512, 1024, 2048)):
        super().__init__()
        self.discs = nn.ModuleList(_ResDisc(n) for n in ffts)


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
