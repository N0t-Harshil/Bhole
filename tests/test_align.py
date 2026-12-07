import pytest
import torch

from bhole import align


def _oracle_first_frames(log_probs, tokens):
    F = pytest.importorskip("torchaudio.functional")
    if not hasattr(F, "forced_align"):
        pytest.skip("torchaudio has no forced_align")
    ali, _ = F.forced_align(log_probs[None], torch.tensor([tokens], dtype=torch.int32), blank=0)
    firsts, prev = [], 0
    for t, lab in enumerate(ali[0].tolist()):
        if lab != 0 and lab != prev:
            firsts.append(t)
        prev = lab
    return firsts


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_viterbi_matches_oracle(seed):
    g = torch.Generator().manual_seed(seed)
    T, V = 60, 29
    lp = torch.randn(T, V, generator=g).log_softmax(-1)
    tokens = [8, 5, 12, 12, 15, 1, 23, 15]  # "hello wo" (double l needs a blank between)
    firsts, score = align.viterbi(lp, tokens)
    assert firsts == _oracle_first_frames(lp, tokens)
    assert len(firsts) == len(tokens) and score < 0


def test_viterbi_long_sentence_matches_oracle():
    """> 63 tokens = > 127 CTC states: the int8 backpointers once overflowed here."""
    g = torch.Generator().manual_seed(3)
    tokens = [(i * 7) % 27 + 1 for i in range(90)]
    lp = torch.randn(400, 29, generator=g).log_softmax(-1)
    firsts, _ = align.viterbi(lp, tokens)
    assert firsts == _oracle_first_frames(lp, tokens)


def test_viterbi_impossible_raises():
    lp = torch.randn(3, 29).log_softmax(-1)
    with pytest.raises(ValueError):
        align.viterbi(lp, [8, 5, 12, 12])


def test_durations_sum_and_min():
    d = align.durations([0, 2, 3, 9], total_frames=12, n_out_frames=57, ratio=57 / 12)
    assert sum(d) == 57 and min(d) >= 1 and len(d) == 4
    d2 = align.durations([0, 1, 2, 3], total_frames=4, n_out_frames=5, ratio=5 / 4)
    assert sum(d2) == 5 and min(d2) >= 1


def test_durations_too_few_frames_raises():
    with pytest.raises(ValueError):
        align.durations([0, 1, 2], total_frames=3, n_out_frames=2, ratio=1.0)
