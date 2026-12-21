"""Audio loading and features. No learnable parameters here."""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

STT_SR, STT_HOP = 16000, 160
TTS_SR, TTS_HOP, TTS_NFFT, TTS_MELS = 24000, 256, 1024, 100


def load(path: str, sr: int) -> torch.Tensor:
    """Any file soundfile can read -> mono float32 tensor at `sr`."""
    import soundfile as sf

    wav, file_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav.mean(axis=1))
    if file_sr != sr:
        wav = torchaudio.functional.resample(wav, file_sr, sr)
    return wav


class STTMel(nn.Module):
    """16 kHz wave (B, S) -> per-utterance normalised log-mel (B, 80, T); padding is zero."""

    def __init__(self, n_mels: int = 80):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            STT_SR, n_fft=400, win_length=400, hop_length=STT_HOP, n_mels=n_mels)

    def forward(self, wav, lens):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            x = torch.log(self.mel(wav.float()) + 1e-6)
        lens = lens // STT_HOP + 1
        mask = (torch.arange(x.shape[-1], device=x.device)[None] < lens[:, None]).unsqueeze(1)
        n = lens.clamp(min=1)[:, None, None].float()
        mean = (x * mask).sum(-1, keepdim=True) / n
        var = (((x - mean) * mask) ** 2).sum(-1, keepdim=True) / n
        return (x - mean) / torch.sqrt(var + 1e-5) * mask, lens


class TTSMel(nn.Module):
    """24 kHz wave (B, S) -> log-mel (B, 100, S // 256 + 1). Same features for TTS target and vocoder input."""

    def __init__(self):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            TTS_SR, n_fft=TTS_NFFT, win_length=TTS_NFFT, hop_length=TTS_HOP,
            n_mels=TTS_MELS, f_min=0.0, f_max=TTS_SR / 2, power=1.0)

    def forward(self, wav):
        with torch.autocast(device_type=wav.device.type, enabled=False):
            return torch.log(self.mel(wav.float()).clamp(min=1e-5))


def pitch(wav: torch.Tensor, sr: int = TTS_SR, hop: int = TTS_HOP, fmin: float = 60.0,
          fmax: float = 400.0, frame: int = 1024, threshold: float = 0.45) -> torch.Tensor:
    """Log-F0 per hop (0 = unvoiced) from normalised autocorrelation. Frames line up with TTSMel.
    wav (S,) -> (S // hop + 1,), or batched (B, S) -> (B, S // hop + 1); runs on wav's device."""
    wav = wav.float()
    lead = wav.shape[:-1]
    padded = F.pad(wav.reshape(-1, wav.shape[-1]), (frame // 2, frame // 2))
    frames = padded.unfold(-1, frame, hop)[:, : wav.shape[-1] // hop + 1]  # (B, N, frame)
    n_fr = frames.shape[1]
    frames = frames.reshape(-1, frame)
    frames = frames - frames.mean(-1, keepdim=True)
    frames = frames * torch.hann_window(frame, device=wav.device)
    spec = torch.fft.rfft(frames, n=2 * frame)
    ac = torch.fft.irfft(spec.abs() ** 2, n=2 * frame)[:, :frame]
    energy = ac[:, :1]
    norm = ac / energy.clamp(min=1e-8)
    lo, hi = int(sr / fmax), int(sr / fmin)
    seg = norm[:, lo:hi + 1]
    peak, idx = seg.max(-1)
    lag = (idx + lo).float()
    # parabolic interpolation around the peak for sub-sample accuracy
    i = (idx + lo).clamp(1, frame - 2)
    a, b, c = norm.gather(1, (i - 1)[:, None])[:, 0], norm.gather(1, i[:, None])[:, 0], norm.gather(1, (i + 1)[:, None])[:, 0]
    denom = a - 2 * b + c
    lag = lag + torch.where(denom.abs() > 1e-8, 0.5 * (a - c) / denom, torch.zeros_like(denom))
    rms = (energy[:, 0] / frame).sqrt()
    voiced = (peak > threshold) & (rms > 1e-3)
    out = torch.where(voiced, torch.log(sr / lag.clamp(min=1.0)), torch.zeros_like(lag))
    return out.reshape(*lead, n_fr)
