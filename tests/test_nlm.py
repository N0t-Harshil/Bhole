import math

import numpy as np
import torch

from bhole import nlm
from bhole.lm import BeamDecoder
from bhole.text import CHAR2ID, VOCAB


def _tiny(lines, steps=150):
    torch.manual_seed(0)
    return nlm.train_charlm(lines, steps=steps, batch=8, length=32, lr=1e-2, device="cpu", log=lambda *_: None,
                            d=48, layers=1, emb=16)


def test_incremental_scorer_matches_full_forward():
    m = nlm.CharLM(d=32, layers=2, emb=8).eval()
    sc = nlm.CharScorer(m)
    text = "the cat"
    sc.ensure([text[:i] for i in range(1, len(text) + 1)])
    ids = [nlm.BOUND] + nlm.encode_line(text)
    with torch.no_grad():
        full = m(torch.tensor([ids]))[0][0].log_softmax(-1)
    for i in range(len(text)):
        assert math.isclose(sc.logp(text[:i], ids[i + 1]), full[i, ids[i + 1]].item(), abs_tol=1e-4)


def test_training_learns_and_save_roundtrip():
    lines = ["the cat sat on the mat"] * 50
    m = _tiny(lines)
    assert nlm.bits_per_char(m, lines[:5]) < 1.5
    again = nlm.load(nlm.save(m, {"gamma": 0.7}))
    assert again.params["gamma"] == 0.7
    assert abs(nlm.bits_per_char(again, lines[:5]) - nlm.bits_per_char(m, lines[:5])) < 0.05


def test_charlm_fixes_an_ambiguous_letter():
    m = _tiny(["the cat sat on the mat"] * 50, steps=200)
    # acoustics say "the cat" but are unsure between c and k at the third frame
    seq = ["t", "h", "e", " ", ("c", "k"), "a", "t"]
    lp = np.full((len(seq) * 2, len(VOCAB)), -20.0, dtype=np.float32)
    for i, s in enumerate(seq):
        if isinstance(s, tuple):
            lp[2 * i, CHAR2ID[s[0]]], lp[2 * i, CHAR2ID[s[1]]] = math.log(0.45), math.log(0.55)
        else:
            lp[2 * i, CHAR2ID[s]] = 0.0
        lp[2 * i + 1, 0] = 0.0
    assert BeamDecoder(beam=8).decode(lp) == "the kat"
    assert BeamDecoder(beam=8, clm=m, gamma=1.0, beta=0.0).decode(lp) == "the cat"
