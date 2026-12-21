import torch

from bhole import stt
from bhole.audio import STTMel


def _tiny():
    return stt.BholeSTT(d=32, n=1, heads=2)


def test_default_size_in_range():
    n = sum(p.numel() for p in stt.BholeSTT().parameters())
    assert 7e6 <= n <= 10e6


def test_forward_lengths():
    m = _tiny().eval()
    feat, lens = torch.randn(2, 80, 101), torch.tensor([101, 60])
    logits, ol = m(feat, lens)
    f = lambda t: ((t - 3) // 2 + 1 - 3) // 2 + 1
    assert logits.shape == (2, f(101), 29) and ol.tolist() == [f(101), f(60)]


def test_wer_cer():
    assert abs(stt.wer(["a b c"], ["a x c"]) - 1 / 3) < 1e-9
    assert stt.cer(["abc"], ["abd"]) == 1 / 3


def test_greedy_collapses_repeats_and_blanks():
    ids = torch.tensor([[0, 8, 8, 0, 5, 1, 1, 12, 0, 12, 15]])  # h h _ e ' ' j _ j m
    logits = torch.nn.functional.one_hot(ids, 29).float()
    vocab = stt.VOCAB
    expected = "".join(vocab[i] for i in [8, 5, 1, 12, 12, 15])
    assert stt.greedy(logits, torch.tensor([11])) == [" ".join(expected.split())]


def test_save_load_same_logits(tmp_path):
    m = _tiny().eval()
    p = tmp_path / "m.pt"
    stt.save_inference(m, p)
    m2, fe = stt.load_stt(p, "cpu")
    assert isinstance(fe, STTMel)
    feat, lens = torch.randn(1, 80, 50), torch.tensor([50])
    assert torch.allclose(m(feat, lens)[0], m2(feat, lens)[0], atol=1e-2)


def test_transcribe_tiny_audio_returns_empty():
    m = _tiny().eval()
    assert stt.transcribe(m, STTMel(), torch.zeros(800), "cpu") == ""


def test_transcribe_long_audio_is_chunked():
    m = _tiny().eval()
    calls = []
    orig = m.forward
    m.forward = lambda *a, **k: (calls.append(a[0].shape[-1]), orig(*a, **k))[1]
    out = stt.transcribe(m, STTMel(), torch.randn(16000 * 95) * 0.1, "cpu", chunk_s=30)
    assert isinstance(out, str) and 1 <= len(calls) <= 4 and max(calls) <= 30 * 100 + 1


def test_loops_keep_size_and_old_config():
    a, b = stt.BholeSTT(d=64, n=2), stt.BholeSTT(d=64, n=2, loops=2)
    assert "loops" not in a.config and b.config["loops"] == 2
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    b.load_state_dict(a.state_dict())
