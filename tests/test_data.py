import numpy as np
import soundfile as sf
import torch

from bhole import data


def _wav(tmp_path, name, seconds, sr=16000):
    p = tmp_path / name
    sf.write(p, (np.random.default_rng(0).standard_normal(int(sr * seconds)) * 0.1).astype("float32"), sr)
    return str(p)


def test_jsonl_round_trip(tmp_path):
    rows = [{"a": 1, "t": "x"}, {"a": 2, "t": "y"}]
    data.write_jsonl(tmp_path / "m.jsonl", rows)
    assert data.read_jsonl(tmp_path / "m.jsonl") == rows


def test_bucket_batches_budget_and_coverage():
    durs = list(np.random.default_rng(1).uniform(1, 15, 500)) + [40.0]
    batches = data.bucket_batches(durs, max_seconds=60, max_items=16, seed=3)
    seen = sorted(i for b in batches for i in b)
    assert seen == list(range(len(durs)))
    for b in batches:
        assert len(b) <= 16
        assert len(b) == 1 or max(durs[i] for i in b) * len(b) <= 60


def test_stt_dataset_speed_perturb(tmp_path):
    rows = [{"path": _wav(tmp_path, "a.wav", 1.0), "text": "hi there", "duration": 1.0}]
    plain = data.STTDataset(rows)
    w, ids = plain[0]
    assert w.numel() == 16000 and ids.tolist() == data.encode("hi there")
    pert = data.STTDataset(rows, speed_perturb=True)
    lens = {pert[0][0].numel() for _ in range(40)}
    targets = (16000, 16000 / 0.9, 16000 / 1.1)
    assert all(min(abs(n - t) for t in targets) <= 1 for n in lens) and len(lens) >= 2


def test_stt_collate():
    b = [(torch.ones(5), torch.tensor([3, 4])), (torch.ones(3), torch.tensor([5]))]
    W, wl, T, tl = data.stt_collate(b)
    assert W.shape == (2, 5) and wl.tolist() == [5, 3] and T.tolist() == [3, 4, 5] and tl.tolist() == [2, 1]
    assert W[1, 3:].abs().sum() == 0


def test_tts_dataset_and_collate(tmp_path):
    rows = []
    for i, (n, t) in enumerate([(4, 10), (6, 15)]):
        p = tmp_path / f"f{i}.pt"
        torch.save({"mel": torch.randn(t, 100), "pitch": torch.rand(n), "dur": torch.full((n,), t // n),
                    "ids": torch.arange(1, n + 1), "spk": i}, p)
        rows.append({"feat": str(p)})
    ds = data.TTSDataset(rows)
    batch = data.tts_collate([ds[0], ds[1]])
    assert batch["ids"].shape == (2, 6) and batch["ids_lens"].tolist() == [4, 6]
    assert batch["mel"].shape == (2, 15, 100) and batch["mel_lens"].tolist() == [10, 15]
    assert batch["spk"].tolist() == [0, 1] and batch["dur"].shape == (2, 6) and batch["pitch"].shape == (2, 6)


def test_voc_dataset_segments(tmp_path):
    rows = [{"path": _wav(tmp_path, "v.wav", 1.0, sr=24000)}, {"path": _wav(tmp_path, "short.wav", 0.1, sr=24000)}]
    ds = data.VocDataset(rows, segment=8192)
    assert ds[0].shape == (8192,) and ds[1].shape == (8192,)


def test_voc_dataset_gta_segments(tmp_path):
    import soundfile as sf
    from bhole.audio import TTSMel
    wav = torch.randn(24000 * 2) * 0.1
    sf.write(tmp_path / "a.wav", wav.numpy(), 24000)
    mel = TTSMel()(wav[None])[0].T
    torch.save(mel, tmp_path / "a_gta.pt")
    ds = data.VocDataset([{"path": str(tmp_path / "a.wav"), "gta": str(tmp_path / "a_gta.pt")}], segment=8192)
    for p in (0.0, 1.0):
        ds.real_mel_p = p
        y, m = ds[0]
        assert y.shape == (8192,) and m.shape == (8192 // 256 + 1, mel.shape[1])
