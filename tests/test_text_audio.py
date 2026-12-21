import math

import numpy as np
import pytest
import soundfile as sf
import torch

from bhole import audio, text


def test_normalize_spells_numbers_and_strips_punctuation():
    assert text.normalize("Dr. Smith's 2 cats—ok!") == "dr smith's two cats ok"


def test_spell_number_large():
    assert text.spell_number(1984) == "one thousand nine hundred eighty four"
    assert text.spell_number(0) == "zero"
    assert text.spell_number(15) == "fifteen"


def test_encode_decode_round_trip():
    s = "hello world it's me"
    ids = text.encode(s)
    assert text.BLANK not in ids
    assert text.decode(ids) == s
    assert text.VOCAB[:3] == ["<blank>", " ", "'"] and len(text.VOCAB) == 29


def test_normalize_unknown_chars_dropped():
    assert text.normalize("café ¿qué? 😀") == "caf qu"
    assert text.normalize("!!!") == ""


def test_load_resamples_stereo_to_mono(tmp_path):
    p = tmp_path / "s.wav"
    sr = 44100
    data = np.random.default_rng(0).standard_normal((sr, 2)).astype("float32") * 0.1
    sf.write(p, data, sr)
    w = audio.load(str(p), 16000)
    assert w.dim() == 1 and abs(w.numel() - 16000) <= 2
    assert w.dtype == torch.float32


def test_stt_mel_frames_and_normalisation():
    fe = audio.STTMel()
    wav = torch.randn(2, 16000)
    lens = torch.tensor([16000, 8000])
    feat, fl = fe(wav, lens)
    assert feat.shape == (2, 80, 16000 // 160 + 1)
    assert fl.tolist() == [101, 51]
    valid = feat[1, :, :51]
    assert valid.mean(-1).abs().max() < 1e-3
    assert feat[1, :, 51:].abs().max() == 0


def test_tts_mel_shape():
    m = audio.TTSMel()(torch.randn(1, 24000))
    assert m.shape == (1, 100, 24000 // 256 + 1)


def test_pitch_of_sine_and_silence():
    sr = 24000
    t = torch.arange(sr) / sr
    wav = torch.cat([0.5 * torch.sin(2 * math.pi * 200 * t), torch.zeros(sr)])
    f0 = audio.pitch(wav, sr=sr, hop=256)
    n = wav.numel() // 256 + 1
    assert f0.numel() == n
    voiced = f0[10 : n // 2 - 10]
    assert torch.all((voiced - math.log(200)).abs() < 0.03)
    assert torch.all(f0[n // 2 + 10 :] == 0)


def test_pitch_batched_matches_single():
    w = torch.randn(3, 8192) * 0.1
    w[1] = 0.3 * torch.sin(2 * math.pi * 180 * torch.arange(8192) / 24000)
    b = audio.pitch(w)
    assert b.shape == (3, 33) and all(torch.allclose(b[i], audio.pitch(w[i])) for i in range(3))
