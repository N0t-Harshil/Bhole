import json

import numpy as np
import pytest
import soundfile as sf

from bhole import cli, stt, tts, vocoder
from bhole.trainutil import save_fp16


@pytest.fixture
def models(tmp_path):
    s = stt.BholeSTT(d=32, n=1, heads=2)
    stt.save_inference(s, tmp_path / "stt.pt")
    a = tts.BholeTTS(3, d=32, enc=1, dec=1, spk_dim=8, heads=2)
    save_fp16(tmp_path / "ac.pt", "bhole-tts-acoustic", a.config, a.state_dict())
    v = vocoder.BholeVoc(d=32, n=1, heads=2)
    save_fp16(tmp_path / "voc.pt", "bhole-voc", v.config, v.state_dict())
    json.dump([{"id": i, "name": f"spk{i}", "minutes": 1.0} for i in range(3)], open(tmp_path / "spk.json", "w"))
    cli.main(["pack", "--acoustic", str(tmp_path / "ac.pt"), "--vocoder", str(tmp_path / "voc.pt"),
              "--speakers", str(tmp_path / "spk.json"), "--out", str(tmp_path / "tts.pt")])
    return tmp_path


def test_stt_one_line_per_file(models, capsys):
    for i in range(2):
        sf.write(models / f"a{i}.wav", np.zeros(16000, dtype="float32"), 44100)
    cli.main(["stt", "--model", str(models / "stt.pt"), "--audio", str(models / "a0.wav"), str(models / "a1.wav")])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and lines[0].startswith(str(models / "a0.wav"))


def test_stt_with_lm(models, capsys):
    from bhole.lm import build_lm
    build_lm(["the cat sat", "a dog ran"], min_count2=1, min_count3=1).save(models / "lm.npz")
    sf.write(models / "b.wav", np.zeros(16000, dtype="float32"), 16000)
    cli.main(["stt", "--model", str(models / "stt.pt"), "--audio", str(models / "b.wav"), "--lm", str(models / "lm.npz")])
    assert capsys.readouterr().out.startswith(str(models / "b.wav"))


def test_tts_writes_24k_wav(models):
    out = models / "x.wav"
    cli.main(["tts", "--model", str(models / "tts.pt"), "--text", "hello 2 you", "--speaker", "1", "--out", str(out)])
    info = sf.info(str(out))
    assert info.samplerate == 24000 and info.frames > 0


def test_tts_rejects_unspeakable_text(models, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["tts", "--model", str(models / "tts.pt"), "--text", "!!!", "--speaker", "0", "--out", str(models / "y.wav")])
    assert e.value.code != 0 and "no speakable characters" in capsys.readouterr().err


def test_tts_unknown_speaker_exits(models, capsys):
    with pytest.raises(SystemExit):
        cli.main(["tts", "--model", str(models / "tts.pt"), "--text", "hi", "--speaker", "9", "--out", str(models / "z.wav")])
    assert "valid ids are 0..2" in capsys.readouterr().err


def test_speakers_lists(models, capsys):
    cli.main(["speakers", "--model", str(models / "tts.pt")])
    assert "spk2" in capsys.readouterr().out
