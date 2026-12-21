import pytest
import torch

from bhole import tts
from bhole.data import tts_collate


def _tiny(n_spk=3):
    return tts.BholeTTS(n_spk, d=32, enc=1, dec=1, spk_dim=8, heads=2)


def test_default_size_with_1200_speakers():
    n = sum(p.numel() for p in tts.BholeTTS(1200).parameters())
    assert n <= 6e6


def test_text_to_ids_wraps_and_rejects_empty():
    ids = tts.text_to_ids("Hi 2")
    assert ids[0] == 1 and ids[-1] == 1 and len(ids) == len(" hi two ")
    with pytest.raises(ValueError, match="no speakable characters"):
        tts.text_to_ids("!!!")


def test_length_regulate():
    x = torch.arange(6.0).view(1, 3, 2)
    y, lens = tts.length_regulate(x, torch.tensor([[2, 0, 3]]))
    assert y.shape == (1, 5, 2) and lens.tolist() == [5]
    assert y[0, :, 0].tolist() == [0, 0, 4, 4, 4]


def _batch():
    items = []
    for n, spk in [(5, 0), (7, 2)]:
        dur = torch.full((n,), 3)
        items.append({"ids": torch.randint(1, 29, (n,)), "dur": dur, "pitch": torch.rand(n) * 5,
                      "mel": torch.randn(int(dur.sum()), 100), "spk": spk})
    return tts_collate(items)


def test_forward_shapes_and_overfit():
    torch.manual_seed(0)
    m = _tiny()
    b = _batch()
    opt = torch.optim.Adam(m.parameters(), 3e-3)
    losses = []
    for _ in range(30):
        out = m(b["ids"], b["ids_lens"], b["spk"], b["dur"], b["pitch"])
        loss, parts = tts.tts_loss(out, b)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert out["mel"].shape == (2, 21, 100) and out["mel_lens"].tolist() == [15, 21]
    assert set(parts) == {"mel", "dur", "pitch"}
    assert losses[-1] < 0.7 * losses[0]


def test_synthesize_speed_and_unknown_speaker():
    torch.manual_seed(0)
    m = _tiny().eval()
    ids = torch.tensor([tts.text_to_ids("hello there friend")])
    with torch.no_grad():
        m.dur_pred.out.bias.fill_(2.0)  # ~6 frames per character
        a = m.synthesize(ids, spk=1, speed=1.0)
        b = m.synthesize(ids, spk=1, speed=2.0)
    assert a.shape[-1] == 100
    assert abs(b.shape[1] / a.shape[1] - 0.5) < 0.15
    with pytest.raises(ValueError, match="speaker"):
        m.synthesize(ids, spk=3)


def test_pitch_dropout_and_loops_keep_size_and_old_config():
    base = tts.BholeTTS(10)
    assert "pitch_dropout" not in base.config and "loops" not in base.config  # old checkpoints load unchanged
    new = tts.BholeTTS(10, pitch_dropout=0.4, loops=2)
    assert new.pitch_pred.drop.p == 0.4 and new.dur_pred.drop.p == 0.1
    assert new.config["pitch_dropout"] == 0.4 and new.config["loops"] == 2
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in new.parameters())
    new.load_state_dict(base.state_dict())


def test_one_model_with_builtin_head_makes_audio_and_packs(tmp_path):
    from bhole.trainutil import save_fp16
    m = tts.BholeTTS(3, d=32, enc=1, dec=1, spk_dim=16, heads=2, head=dict(d=32, n=1, loops=2)).eval()
    assert m.config["head"] == {"d": 32, "n": 1, "loops": 2}
    assert "head" not in tts.BholeTTS(3, d=32, enc=1, dec=1, spk_dim=16, heads=2).config
    ids = torch.tensor([tts.text_to_ids("hi there")])
    wav = m.synthesize_wave(ids, 1)
    assert wav.dim() == 2 and wav.shape[1] % 256 == 0 and torch.isfinite(wav).all()
    ac, spk, out = tmp_path / "a.pt", tmp_path / "s.json", tmp_path / "t.pt"
    save_fp16(str(ac), "bhole-tts-acoustic", m.config, m.state_dict())
    spk.write_text('[{"id": 0}, {"id": 1}, {"id": 2}]')
    tts.pack(str(ac), None, str(spk), str(out))
    a, voc, _ = tts.load_tts(str(out))
    assert voc is None and tts.speak(a, voc, "hi there", 1).dim() == 1
