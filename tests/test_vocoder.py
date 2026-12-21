import math

import torch

from bhole import vocoder
from bhole.audio import TTSMel


def test_generator_size():
    assert sum(p.numel() for p in vocoder.BholeVoc().parameters()) <= 2e6


def test_output_length_matches_segment():
    v = vocoder.BholeVoc(d=32, n=1, heads=2).eval()
    mel = TTSMel()(torch.randn(1, 8192)).transpose(1, 2)  # (1, 33, 100)
    assert v(mel).shape == (1, 8192)


def test_discriminators_accept_segment():
    wav = torch.randn(2, 8192)
    for D in (vocoder.MultiPeriodDisc(), vocoder.MultiResDisc()):
        logits, fmaps = D(wav)
        assert len(logits) == len(fmaps) > 0 and all(l.shape[0] == 2 for l in logits)


def test_losses_are_scalars():
    y, yh = torch.randn(2, 8192), torch.randn(2, 8192)
    D = vocoder.MultiPeriodDisc()
    (lr, fr), (lf, ff) = D(y), D(yh)
    for v in (vocoder.mrstft_loss(yh, y), vocoder.disc_loss(lr, lf), vocoder.gen_adv_loss(lf),
              vocoder.feat_match_loss(fr, ff)):
        assert v.dim() == 0 and torch.isfinite(v)


def test_overfit_one_segment():
    torch.manual_seed(0)
    t = torch.arange(8192) / 24000
    y = sum(0.2 * torch.sin(2 * math.pi * f * t) for f in (220, 440, 660))[None]
    mel = TTSMel()(y).transpose(1, 2)
    v = vocoder.BholeVoc(d=64, n=2, heads=2)
    opt = torch.optim.Adam(v.parameters(), 2e-3)
    first = None
    for _ in range(100):
        loss = vocoder.mrstft_loss(v(mel), y)
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5 * first


def test_source_filter_mode_shapes_config_and_old_files():
    plain = vocoder.BholeVoc(d=32, n=1, heads=2)
    assert "sf" not in plain.config  # older vocoder files keep loading unchanged
    v = vocoder.BholeVoc(d=32, n=1, heads=2, sf=True).eval()
    assert v.config["sf"] is True
    mel = TTSMel()(torch.randn(2, 8192)).transpose(1, 2)
    wav, lf0, vl = v(mel, aux=True)
    assert wav.shape == (2, 8192) and lf0.shape == vl.shape == (2, 33) and torch.isfinite(wav).all()
    again = vocoder.BholeVoc(**v.config)
    again.load_state_dict(v.state_dict())


def test_source_pulse_train_has_harmonics_at_f0():
    v = vocoder.BholeVoc(d=32, n=1, heads=2, sf=True)
    lf0 = torch.full((1, 33), math.log(200.0))
    pulse, noise = v._source(lf0, 8192)
    spec = torch.fft.rfft(pulse[0] * torch.hann_window(8192)).abs()
    hz = torch.fft.rfftfreq(8192, 1 / 24000)
    peak = hz[spec[: int(1000 / hz[1])].argmax()]
    assert abs(peak.item() % 200) < 10 or abs(peak.item() % 200 - 200) < 10
    unvoiced, _ = v._source(torch.zeros(1, 33), 8192)
    assert unvoiced.abs().max() == 0 and noise.std() > 0.5


def test_source_filter_learns_a_tone():
    torch.manual_seed(0)
    t = torch.arange(8192) / 24000
    y = sum(0.2 / k * torch.sin(2 * math.pi * 200 * k * t) for k in (1, 2, 3))[None]
    mel = TTSMel()(y).transpose(1, 2)
    f0 = torch.full((1, mel.shape[1]), math.log(200.0))
    v = vocoder.BholeVoc(d=64, n=2, heads=2, sf=True)
    opt = torch.optim.Adam(v.parameters(), 2e-3)
    first = None
    for _ in range(100):
        loss = vocoder.mrstft_loss(v(mel, f0=f0), y)
        first = first if first is not None else loss.item()
        opt.zero_grad(); loss.backward(); opt.step()
    assert loss.item() < 0.5 * first
