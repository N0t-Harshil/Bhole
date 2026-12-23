import torch

from bhole.g2p import EOS, BOS, G2P, G2PNet, SYMBOLS, pack_lexicon, phone_ids, unpack_lexicon
from bhole.train_tts2 import collate, frame_durations, tf_prob, DEFAULTS
from bhole.tts2 import BholeTTS2, cepstrum_filter, frame_energy, pulse_source

LEX = {"is": "ɪz", "it": "ɪt", "five": "fˈIv", "o'clock": "əklˈɑk", "really": "ɹˈiᵊli", "the": "ði", "a": "A",
       "apple": "ˈæpᵊl", "dog": "dˈɔɡ", "cat": "kˈæt", "jump": "ʤˈʌmp", "B": "bˈi"}


def test_phonemize_words_punctuation_numbers_and_function_words():
    g = G2P(LEX)
    assert g.phonemize("Is it 5 o'clock, really?") == "ɪz ɪt fˈIv əklˈɑk, ɹˈiᵊli?"
    assert g.phonemize("The apple, the dog. A cat") == "ði ˈæpᵊl, ðə dˈɔɡ. ɐ kˈæt"
    assert g.phonemize("cats jumped") == "kˈæts ʤˈʌmpt"
    assert g.phonemize("BHOLE, Bhole's bhole") == "bˈOlˌA, bˈOlˌAz bˈOlˌA"


def test_unknown_words_use_the_net_and_lexicon_round_trips():
    g = G2P(LEX, G2PNet(d=32, enc=1, dec=1, heads=2, ff=64).eval())
    out = g.phonemize("zzyzx dog")
    assert out.endswith("dˈɔɡ") and all(c in SYMBOLS for c in out)
    assert unpack_lexicon(pack_lexicon(LEX)) == LEX
    ids = phone_ids("ɪz ɪt.")
    assert ids[0] == BOS and ids[-1] == EOS and len(ids) == 8


def test_frame_durations_cover_every_frame():
    d = frame_durations([14, 2, 3, 1, 15, 6, 1], 600 * 42)
    assert int(d.sum()) == 600 * 42 // 256 + 1 and (d >= 0).all()


def test_teacher_forcing_ramp():
    c = dict(DEFAULTS)
    assert tf_prob(0, c) == 1.0 and tf_prob(c["tf_hold"] + c["tf_ramp"], c) == 0.0
    assert 0 < tf_prob(c["tf_hold"] + c["tf_ramp"] // 2, c) < 1


def test_flat_cepstrum_is_a_pure_gain_and_pulse_has_unit_rms():
    x = torch.randn(1, 6000)
    Fn = 6000 // 128 + 1
    y = cepstrum_filter(x, torch.zeros(1, Fn, 80), torch.zeros(1, Fn, 16), torch.full((1, Fn), -1.0), 512, 128)
    assert torch.allclose(y, x * torch.exp(torch.tensor(-1.0)), atol=1e-3)
    p = pulse_source(torch.full((1, 40), torch.log(torch.tensor(150.0))), torch.ones(1, 40), 9984)
    assert 0.7 < float(p.pow(2).mean().sqrt()) < 1.3
    assert frame_energy(torch.zeros(2, 2560)).shape == (2, 11)


def test_model_trains_on_a_batch_and_synthesizes():
    m = BholeTTS2(2, d=64, enc=1, enc_loops=1, pros=1, dec=1, dec_loops=2, cond=8)
    batch = collate([{"ids": torch.tensor(phone_ids("ɪz ɪt")), "dur": torch.tensor([3, 2, 2, 1, 2, 2, 3]),
                      "wav": torch.randn(15 * 256), "spk": 0},
                     {"ids": torch.tensor(phone_ids("ɪt")), "dur": torch.tensor([2, 2, 2, 3]),
                      "wav": torch.randn(8 * 256), "spk": 1}])
    T = int(batch["dur"].sum(1).max())
    pros = torch.zeros(2, T, 3)
    pros[..., 1] = 1.0  # voiced, so the teacher-forced sample drives the harmonic branch whatever the init
    out = m(batch["ids"], batch["ids_lens"], batch["spk"], batch["dur"], pros, torch.tensor([True, False]))
    assert out["wave"].shape == (2, (T - 1) * 256) and out["pros"].shape == (2, T, 3)
    out["wave"].pow(2).mean().backward()
    assert m.head.harm.weight.grad.abs().sum() > 0
    w = m.eval().synthesize(batch["ids"][:1], 0)
    assert w.dim() == 2 and torch.isfinite(w).all()
