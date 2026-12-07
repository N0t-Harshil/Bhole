import math

import numpy as np
import pytest
import torch

from bhole.lm import BOS, EOS, BeamDecoder, WordLM, build_lm
from bhole.stt import BholeSTT, greedy, save_inference, load_stt, transcribe
from bhole.text import CHAR2ID, VOCAB

CORPUS = [
    "the cat sat on the mat",
    "the cat ate the rat",
    "a dog sat on the log",
    "the dog ate the cat food",
    "the cat sat",
    "on the mat the cat sat",
]


def tiny_lm(**kw):
    return build_lm(CORPUS, min_count2=1, min_count3=1, **kw)


def test_kn_probabilities_sum_to_one():
    lm = tiny_lm()
    words = [w for w in lm.vocab if w != BOS]
    ids = [lm.word2id[w] for w in words]
    for hist in [(), ("the",), ("the", "cat"), ("sat", "on"), ("dog", "food"), ("zebra",)]:
        h = tuple(lm.word2id.get(w, lm.unk) for w in hist)
        total = sum(math.exp(lm.score(h, i)) for i in ids)
        assert total == pytest.approx(1.0, abs=2e-3), (hist, total)


def test_lm_prefers_seen_continuation():
    lm = tiny_lm()
    w = lm.word2id
    assert lm.score((w["the"], w["cat"]), w["sat"]) > lm.score((w["the"], w["cat"]), w["log"])


def test_save_load_roundtrip(tmp_path):
    lm = tiny_lm()
    p = tmp_path / "lm.npz"
    lm.save(p)
    lm2 = WordLM.load(p)
    w = lm.word2id
    for h, x in [((w["the"], w["cat"]), w["sat"]), ((w["on"],), w["the"]), ((), w["dog"])]:
        assert lm2.score(h, x) == pytest.approx(lm.score(h, x), abs=1e-2)


def _frames(text, ambiguous=None):
    """Peaky CTC log-probs spelling `text` (char, blank, ...). ambiguous={pos: (alt_char, p_alt)}."""
    rows = []
    for i, ch in enumerate(text):
        p = np.full(len(VOCAB), 1e-4)
        if ambiguous and i in ambiguous:
            alt, pa = ambiguous[i]
            p[CHAR2ID[alt]] = pa
            p[CHAR2ID[ch]] = 1 - pa
        else:
            p[CHAR2ID[ch]] = 1.0
        rows.append(p / p.sum())
        b = np.full(len(VOCAB), 1e-4); b[0] = 1.0
        rows.append(b / b.sum())
    return np.log(np.stack(rows)).astype(np.float32)


def test_beam_without_lm_matches_greedy():
    # peaky frames (like a trained CTC model): the best prefix is the greedy one
    rng = np.random.default_rng(0)
    for _ in range(10):
        labels = np.where(rng.random(80) < 0.5, 0, rng.integers(1, len(VOCAB), 80))
        p = np.full((80, len(VOCAB)), 0.05 / (len(VOCAB) - 1))
        p[np.arange(80), labels] = 0.95
        lp = torch.tensor(np.log(p), dtype=torch.float32)
        g = greedy(lp[None], torch.tensor([80]))[0]
        assert BeamDecoder(None).decode(lp.numpy()) == g


def test_lm_fixes_spelling():
    lm = tiny_lm()
    # acoustics slightly prefer "the cad sat" (d at position 6 with p=0.6); the LM knows "cat"
    lp = _frames("the cat sat", ambiguous={6: ("d", 0.6)})
    assert BeamDecoder(None).decode(lp) == "the cad sat"
    assert BeamDecoder(lm, alpha=0.8, beta=0.5).decode(lp) == "the cat sat"


def test_transcribe_with_decoder(tmp_path):
    torch.manual_seed(0)
    p = tmp_path / "m.pt"
    save_inference(BholeSTT(d=32, n=1), p)
    m, fe = load_stt(p)
    out = transcribe(m, fe, torch.randn(16000) * 0.1, decoder=BeamDecoder(tiny_lm()))
    assert isinstance(out, str)


def test_collect_log_probs_matches_evaluate(tmp_path):
    import soundfile as sf
    from bhole.lm import decode_many
    from bhole.stt import collect_log_probs, evaluate
    torch.manual_seed(0)
    rows = []
    for i, sec in enumerate([1.0, 0.6, 1.4]):
        p = tmp_path / f"{i}.wav"
        sf.write(p, (torch.randn(int(16000 * sec)) * 0.1).numpy(), 16000)
        rows.append({"path": str(p), "text": "hello there", "duration": sec})
    save_inference(BholeSTT(d=32, n=1), tmp_path / "m.pt")
    m, fe = load_stt(tmp_path / "m.pt")
    lps = collect_log_probs(m, fe, rows, num_workers=0)
    ev = evaluate(m, fe, rows, num_workers=0)
    hyp = {path: h for path, _, h in ev["pairs"]}
    assert [len(x) for x in lps] == [BholeSTT.out_lens(torch.tensor(int(16000 * r["duration"]) // 160 + 1)).item() for r in rows]
    assert [greedy(torch.tensor(x)[None], torch.tensor([len(x)]))[0] for x in lps] == [hyp[r["path"]] for r in rows]
    assert decode_many(lps, None, workers=1) is not None
