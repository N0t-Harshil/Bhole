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
