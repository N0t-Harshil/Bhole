"""The NumPy half of the ONNX TTS runtime must match bhole.tts2 (no model files needed)."""
import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
from bhole import onnx_tts as ox  # noqa: E402
from bhole import tts2  # noqa: E402


def test_cepstrum_filter_matches_torch():
    g = torch.Generator().manual_seed(0)
    S, Fn = 6000, 6000 // 128 + 1
    x = torch.randn(1, S, generator=g)
    cc, ca = 0.1 * torch.randn(1, Fn, 80, generator=g), 0.1 * torch.randn(1, Fn, 16, generator=g)
    gain = torch.randn(1, Fn, generator=g) * 0.3
    ref = tts2.cepstrum_filter(x, cc, ca, gain, 512, 128)[0].numpy()
    got = ox.cepstrum_filter(x[0].numpy(), cc[0].numpy(), ca[0].numpy(), gain[0].numpy(), 512, 128)
    assert np.abs(got - ref).max() < 1e-3


def test_pulse_source_and_expand_match_torch():
    lf0 = torch.log(torch.linspace(90, 260, 40))[None]
    ref = tts2.pulse_source(lf0, torch.ones(1, 40), 39 * 256, random_phase=False)[0].numpy()
    got = ox.pulse_source(lf0[0].numpy(), 39 * 256)
    assert np.abs(got - ref).max() < 1e-3 * np.abs(ref).max()  # torch works in float32, peaks reach ~15
    h, dur = torch.randn(1, 5, 8), torch.tensor([[1, 3, 2, 4, 1]])
    x, feat, _ = tts2.expand(h, dur)
    gx, gf = ox.expand(h[0].numpy(), dur[0].numpy())
    assert np.allclose(gx, x[0].numpy()) and np.allclose(gf, feat[0].numpy(), atol=1e-6)
