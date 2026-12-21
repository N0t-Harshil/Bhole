"""Tiny end-to-end runs of every trainer on synthetic data (CPU)."""
import json

import numpy as np
import soundfile as sf
import torch

from bhole import data, stt, train_stt, train_tts, train_voc, prepare_tts
from bhole.trainutil import Checkpointer, cosine_lr


def _wavs(tmp_path, sr, n=8, prefix="a"):
    rng = np.random.default_rng(0)
    rows = []
    words = "the quick brown fox jumps over a lazy dog".split()
    for i in range(n):
        dur = float(rng.uniform(1.0, 2.0))
        p = tmp_path / f"{prefix}{i}.wav"
        sf.write(p, (rng.standard_normal(int(sr * dur)) * 0.1).astype("float32"), sr)
        rows.append({"path": str(p), "text": " ".join(rng.choice(words, 3)), "duration": dur,
                     "speaker": f"s{i % 2}"})
    return rows


def test_cosine_lr():
    assert cosine_lr(0, 10, 100) == 0.1 and cosine_lr(10, 10, 100) == 1.0
    assert abs(cosine_lr(100, 10, 100) - 0.01) < 1e-9


def test_checkpointer_average(tmp_path):
    ck = Checkpointer(tmp_path)
    for s, v in [(1, 1.0), (2, 3.0)]:
        ck.save(s, model={"w": torch.tensor([v])}, extra=s)
    assert ck.load()["step"] == 2 and ck.load()["extra"] == 2
    assert ck.average_last(2)["w"].item() == 2.0


def _stt_cfg(tmp_path, rows, steps):
    data.write_jsonl(tmp_path / "train.jsonl", rows)
    return {"run_dir": str(tmp_path / "stt_run"), "train_manifest": str(tmp_path / "train.jsonl"),
            "dev_manifest": str(tmp_path / "train.jsonl"), "model": {"d": 32, "n": 1, "heads": 2},
            "steps": steps, "batch_seconds": 6, "max_batch": 4, "warmup": 2, "log_every": 2,
            "eval_every": 3, "save_every": 2, "num_workers": 0, "dev_subset": 4, "average_last": 2,
            "out": str(tmp_path / "bhole_stt.pt")}


def test_train_stt_runs_and_resumes(tmp_path):
    rows = _wavs(tmp_path, 16000)
    r1 = train_stt.main(_stt_cfg(tmp_path, rows, 6))
    assert r1 == {"start_step": 0, "step": 6}
    r2 = train_stt.main(_stt_cfg(tmp_path, rows, 10))
    assert r2 == {"start_step": 6, "step": 10}
    log = data.read_jsonl(tmp_path / "stt_run" / "metrics.jsonl")
    assert any("dev_wer" in r for r in log) and log[-1]["step"] == 10
    m, fe = stt.load_stt(tmp_path / "bhole_stt.pt")
    assert m.config["d"] == 32


def test_train_stt_init_from_finished_model(tmp_path):
    rows = _wavs(tmp_path, 16000)
    torch.manual_seed(1)
    src = stt.BholeSTT(d=32, n=1, heads=2)
    stt.save_inference(src, tmp_path / "v1.pt")
    cfg = _stt_cfg(tmp_path, rows, 0)
    cfg.update(init=str(tmp_path / "v1.pt"), run_dir=str(tmp_path / "v2_run"), out=str(tmp_path / "v2.pt"),
               average_last=1)
    train_stt.main(cfg)   # 0 steps: the exported model must be exactly the init weights
    m, _ = stt.load_stt(tmp_path / "v2.pt")
    ref, _ = stt.load_stt(tmp_path / "v1.pt")
    for (k, a), b in zip(m.state_dict().items(), ref.state_dict().values()):
        assert torch.equal(a, b), k


def test_prepare_then_train_tts(tmp_path):
    rows = _wavs(tmp_path, 24000, prefix="t")
    m = stt.BholeSTT(d=32, n=1, heads=2)
    stt.save_inference(m, tmp_path / "stt.pt")
    data.write_jsonl(tmp_path / "tts_rows.jsonl", rows)
    summary = prepare_tts.main({"stt": str(tmp_path / "stt.pt"), "manifest": str(tmp_path / "tts_rows.jsonl"),
                                "out_dir": str(tmp_path / "feats"), "min_score": -1e9, "num_workers": 0})
    assert summary["kept"] == 8
    feats = data.read_jsonl(tmp_path / "feats" / "features.jsonl")
    speakers = json.load(open(tmp_path / "feats" / "speakers.json"))
    assert len(speakers) == 2
    item = data.TTSDataset(feats)[0]
    assert int(item["dur"].sum()) == item["mel"].shape[0] and item["ids"][0] == 1

    cfg = {"run_dir": str(tmp_path / "tts_run"), "train_manifest": str(tmp_path / "feats" / "features.jsonl"),
           "dev_manifest": str(tmp_path / "feats" / "features.jsonl"), "speakers": str(tmp_path / "feats" / "speakers.json"),
           "model": {"d": 32, "enc": 1, "dec": 1, "spk_dim": 8, "heads": 2}, "steps": 6, "batch_frames": 600,
           "max_batch": 4, "warmup": 2, "log_every": 2, "eval_every": 3, "save_every": 2, "num_workers": 0,
           "out": str(tmp_path / "acoustic.pt")}
    assert train_tts.main(cfg) == {"start_step": 0, "step": 6}
    cfg["steps"] = 8
    assert train_tts.main(cfg) == {"start_step": 6, "step": 8}
    assert (tmp_path / "acoustic.pt").exists()


def test_train_voc_runs_and_resumes(tmp_path):
    rows = _wavs(tmp_path, 24000, prefix="v")
    data.write_jsonl(tmp_path / "voc.jsonl", rows)
    cfg = {"run_dir": str(tmp_path / "voc_run"), "train_manifest": str(tmp_path / "voc.jsonl"),
           "model": {"d": 32, "n": 1, "heads": 2}, "steps": 4, "batch_size": 2, "segment": 4096,
           "gan_start": 2, "log_every": 2, "save_every": 2, "num_workers": 0, "out": str(tmp_path / "voc.pt")}
    assert train_voc.main(cfg) == {"start_step": 0, "step": 4}
    cfg["steps"] = 6
    assert train_voc.main(cfg) == {"start_step": 4, "step": 6}
    log = data.read_jsonl(tmp_path / "voc_run" / "metrics.jsonl")
    assert any("adv" in r for r in log)


def test_fit_steps_to_budget():
    from bhole.trainutil import fit_steps
    assert fit_steps(steps=1000, done=50, elapsed=10.0, budget=100.0) == 485
    assert fit_steps(steps=100, done=50, elapsed=10.0, budget=100.0) == 100  # never more than asked


def test_train_stt_fit_to_budget_exports(tmp_path):
    rows = _wavs(tmp_path, 16000)
    cfg = _stt_cfg(tmp_path, rows, 10_000)
    cfg.update(fit_to_budget=True, calib_steps=3, max_seconds=4.0)
    r = train_stt.main(cfg)
    assert 3 <= r["step"] < 10_000 and (tmp_path / "bhole_stt.pt").exists()
    state = torch.load(tmp_path / "stt_run" / "last.pt", weights_only=False)
    assert state["config"]["steps"] < 10_000


def test_train_tts_empty_dev_logs_no_fake_loss(tmp_path):
    rows = _wavs(tmp_path, 24000, prefix="e")
    m = stt.BholeSTT(d=32, n=1, heads=2)
    stt.save_inference(m, tmp_path / "stt.pt")
    data.write_jsonl(tmp_path / "rows.jsonl", rows)
    prepare_tts.main({"stt": str(tmp_path / "stt.pt"), "manifest": str(tmp_path / "rows.jsonl"),
                      "out_dir": str(tmp_path / "f"), "min_score": -1e9, "num_workers": 0})
    data.write_jsonl(tmp_path / "empty.jsonl", [])
    cfg = {"run_dir": str(tmp_path / "run"), "train_manifest": str(tmp_path / "f" / "features.jsonl"),
           "dev_manifest": str(tmp_path / "empty.jsonl"), "speakers": str(tmp_path / "f" / "speakers.json"),
           "model": {"d": 32, "enc": 1, "dec": 1, "spk_dim": 8, "heads": 2}, "steps": 4, "batch_frames": 600,
           "max_batch": 4, "warmup": 2, "log_every": 2, "eval_every": 2, "save_every": 2, "num_workers": 0,
           "out": str(tmp_path / "a.pt")}
    train_tts.main(cfg)
    assert not any("dev_loss" in r for r in data.read_jsonl(tmp_path / "run" / "metrics.jsonl"))


def test_train_voc_calibrates_after_gan_starts(tmp_path):
    rows = _wavs(tmp_path, 24000, prefix="g")
    data.write_jsonl(tmp_path / "voc.jsonl", rows)
    cfg = {"run_dir": str(tmp_path / "run"), "train_manifest": str(tmp_path / "voc.jsonl"),
           "model": {"d": 32, "n": 1, "heads": 2}, "steps": 100_000, "batch_size": 2, "segment": 4096,
           "gan_start": 3, "calib_steps": 2, "fit_to_budget": True, "max_seconds": 3.0, "log_every": 50,
           "save_every": 50, "num_workers": 0, "out": str(tmp_path / "voc.pt")}
    train_voc.main(cfg)
    state = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    assert state["config"]["steps"] < 100_000
    assert state["config"]["fitted_at"] == 5  # gan_start + calib_steps: measured with the GAN running


def test_prepare_writes_speakers_atomically(tmp_path, monkeypatch):
    rows = _wavs(tmp_path, 24000, n=2, prefix="p")
    stt.save_inference(stt.BholeSTT(d=32, n=1, heads=2), tmp_path / "stt.pt")
    data.write_jsonl(tmp_path / "rows.jsonl", rows)
    replaced = []
    real = prepare_tts.os.replace
    monkeypatch.setattr(prepare_tts.os, "replace", lambda a, b: (replaced.append(str(b)), real(a, b)))
    prepare_tts.main({"stt": str(tmp_path / "stt.pt"), "manifest": str(tmp_path / "rows.jsonl"),
                      "out_dir": str(tmp_path / "f"), "min_score": -1e9, "num_workers": 0, "start": 0, "end": 2})
    assert any(p.endswith("speakers.json") for p in replaced)


def test_e2e_windows_align_frames_and_audio():
    from bhole.train_e2e import windows
    hidden = torch.arange(100, dtype=torch.float)[None, :, None].repeat(1, 1, 4)
    wav = torch.arange(99 * 256, dtype=torch.float)
    h, y = windows(hidden, torch.tensor([100]), [wav], 8, 256)
    f = int(h[0, 0, 0])
    assert h.shape == (1, 9, 4) and y.shape == (1, 8 * 256) and y[0, 0] == f * 256
