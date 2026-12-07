import sys
import time

import numpy as np
import pytest
import soundfile as sf

from bhole import corpora, jobs


@pytest.fixture(autouse=True)
def _no_huggingface(monkeypatch):
    """Tests never download: Hugging Face 'fails' unless a test fakes hf_shards itself."""
    def offline(*a, **k):
        raise OSError("network disabled in tests")
    monkeypatch.setattr(corpora, "hf_shards", offline)


def _wav(p, seconds, sr):
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(p, np.zeros(int(seconds * sr), dtype="float32"), sr)


def test_librispeech_rows(tmp_path):
    d = tmp_path / "LibriSpeech" / "dev-clean" / "84" / "121123"
    _wav(d / "84-121123-0000.flac", 1.5, 16000)
    _wav(d / "84-121123-0001.flac", 2.0, 16000)
    (d / "84-121123.trans.txt").write_text("84-121123-0000 GO DO YOU HEAR\n84-121123-0001 BUT IN LESS\n")
    rows = corpora.add_durations(corpora.librispeech_rows(tmp_path / "LibriSpeech", ["dev-clean"]))
    assert [r["text"] for r in rows] == ["GO DO YOU HEAR", "BUT IN LESS"]
    assert rows[0]["speaker"] == "84" and abs(rows[1]["duration"] - 2.0) < 1e-3


def test_libritts_rows(tmp_path):
    d = tmp_path / "LibriTTS_R" / "train-clean-100" / "19" / "198"
    _wav(d / "19_198_000000_000000.wav", 1.0, 24000)
    (d / "19_198_000000_000000.normalized.txt").write_text("Northanger Abbey.")
    _wav(d / "19_198_000000_000001.wav", 1.0, 24000)  # no text file -> skipped
    rows = corpora.libritts_rows(tmp_path / "LibriTTS_R", ["train-clean-100"])
    assert len(rows) == 1 and rows[0]["text"] == "Northanger Abbey." and rows[0]["speaker"] == "19"


def test_speaker_genders(tmp_path):
    (tmp_path / "SPEAKERS.txt").write_text(";ID |SEX| SUBSET\n19 | F | train-clean-100\n 26 | M | x\n")
    assert corpora.speaker_genders(tmp_path) == {"19": "F", "26": "M"}
    assert corpora.speaker_genders(tmp_path / "nothing") == {}


def test_job_runs_detached_and_logs(tmp_path):
    pid = jobs.start([sys.executable, "-c", "print('hello from job')"], tmp_path, "demo")
    assert pid > 0
    jobs.wait(tmp_path, "demo", poll=0.2, quiet=True)
    st = jobs.status(tmp_path, "demo")
    assert not st["running"] and "hello from job" in st["tail"]


def test_job_not_started_twice(tmp_path):
    cmd = [sys.executable, "-c", "import time; time.sleep(3)"]
    pid1 = jobs.start(cmd, tmp_path, "slow")
    pid2 = jobs.start(cmd, tmp_path, "slow")
    assert pid1 == pid2 and jobs.status(tmp_path, "slow")["running"]
    jobs.wait(tmp_path, "slow", poll=0.2, quiet=True)


def _tts_archive(tmp_path, name="train_clean_100.tar.gz"):
    import tarfile
    src = tmp_path / "src"
    d = src / "LibriTTS_R" / "train-clean-100" / "19" / "198"
    d.mkdir(parents=True)
    x = (np.sin(np.arange(24000) / 7) * 0.3).astype("float32")
    sf.write(d / "19_198_000000_000000.wav", x, 24000, subtype="PCM_16")
    (d / "19_198_000000_000000.normalized.txt").write_text("Hello there.")
    (src / "LibriTTS_R" / "SPEAKERS.txt").write_text("19 | F | train-clean-100\n")
    srv = tmp_path / "server" / "141"
    srv.mkdir(parents=True)
    with tarfile.open(srv / name, "w:gz") as tf:
        tf.add(src / "LibriTTS_R", arcname="LibriTTS_R")
    return srv.parent, x


def test_get_openslr_streams_to_flac(tmp_path, monkeypatch):
    server, x = _tts_archive(tmp_path)
    monkeypatch.setattr(corpora, "OPENSLR_MIRRORS", ["file:///nonexistent-mirror", server.as_uri()])
    data = tmp_path / "data"
    corpora.get_openslr(141, ["train_clean_100.tar.gz"], data, data / "LibriTTS_R" / "train-clean-100", to_flac=True)
    rows = corpora.add_durations(corpora.libritts_rows(data / "LibriTTS_R", ["train-clean-100"]))
    assert len(rows) == 1 and rows[0]["path"].endswith(".flac") and rows[0]["text"] == "Hello there."
    y, sr = sf.read(rows[0]["path"], dtype="float32")
    assert sr == 24000 and np.abs(y - sf.read(io_roundtrip(x), dtype="float32")[0]).max() == 0
    assert (data / "LibriTTS_R" / "SPEAKERS.txt").exists()
    assert sorted(p.name for p in data.iterdir()) == ["LibriTTS_R"]  # no archive, no temp dir left


def io_roundtrip(x):
    import io
    b = io.BytesIO(); sf.write(b, x, 24000, format="WAV", subtype="PCM_16"); b.seek(0)
    return b


def test_get_openslr_uses_local_archive_then_deletes_it(tmp_path):
    server, _ = _tts_archive(tmp_path)
    data = tmp_path / "data"; data.mkdir()
    (server / "141" / "train_clean_100.tar.gz").rename(data / "train_clean_100.tar.gz")
    corpora.get_openslr(141, ["train_clean_100.tar.gz"], data, data / "LibriTTS_R" / "train-clean-100")
    assert (data / "LibriTTS_R" / "train-clean-100" / "19" / "198" / "19_198_000000_000000.wav").exists()
    assert not (data / "train_clean_100.tar.gz").exists()


def test_get_openslr_links_mounted_copy(tmp_path, monkeypatch):
    import pytest
    d = tmp_path / "kaggle" / "some-dataset" / "LibriSpeech" / "dev-clean" / "84" / "121123"
    d.mkdir(parents=True)
    (d / "84-121123.trans.txt").write_text("84-121123-0000 HI\n")
    (tmp_path / "kaggle" / "tts" / "dev-clean" / "1" / "2").mkdir(parents=True)  # same name, wrong corpus
    monkeypatch.setattr(corpora, "MOUNTED_ROOTS", [str(tmp_path / "kaggle")])
    monkeypatch.setattr(corpora, "OPENSLR_MIRRORS", [])
    hit = corpora.find_mounted("dev-clean", "*/*/*.trans.txt")
    assert hit == tmp_path / "kaggle" / "some-dataset" / "LibriSpeech" / "dev-clean"
    target = tmp_path / "data" / "LibriSpeech" / "dev-clean"
    try:
        corpora.get_openslr(12, ["dev-clean.tar.gz"], tmp_path / "data", target, marker="*/*/*.trans.txt")
    except OSError as e:
        pytest.skip(f"symlinks not allowed here: {e}")
    assert (target / "84" / "121123" / "84-121123.trans.txt").exists()


def test_librispeech_from_hf_parquet(tmp_path, monkeypatch):
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    shards = []
    for k, ids in enumerate([["84-121-0000", "84-121-0001"], ["84-121-0002", "19-7-0000"]]):
        rows = []
        for uid in ids:
            b = io.BytesIO(); sf.write(b, np.zeros(1600, dtype="float32"), 16000, format="FLAC"); spk, ch, _ = uid.split("-")
            rows.append({"audio": {"bytes": b.getvalue(), "path": uid + ".flac"}, "text": f"WORD {uid[-1]}",
                         "speaker_id": int(spk), "chapter_id": int(ch), "id": uid})
        p = tmp_path / f"{k}.parquet"; pq.write_table(pa.Table.from_pylist(rows), p); shards.append(p.as_uri())
    monkeypatch.setattr(corpora, "hf_shards", lambda split: shards)
    corpora.get_openslr(12, ["dev-clean.tar.gz"], tmp_path / "data", tmp_path / "data" / "LibriSpeech" / "dev-clean")
    rows = corpora.add_durations(corpora.librispeech_rows(tmp_path / "data" / "LibriSpeech", ["dev-clean"]))
    assert sorted(r["text"] for r in rows) == ["WORD 0", "WORD 0", "WORD 1", "WORD 2"]  # chapter 121 spans both shards
    assert abs(rows[0]["duration"] - 0.1) < 1e-3
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["LibriSpeech"]


def test_libritts_r_from_hf_parquet(tmp_path, monkeypatch):
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = []
    for uid in ["84_121_000001_000000", "19_7_000002_000001"]:
        b = io.BytesIO(); sf.write(b, np.zeros(2400, dtype="float32"), 24000, format="WAV", subtype="PCM_16")
        spk, ch = uid.split("_")[:2]
        rows.append({"audio": {"bytes": b.getvalue(), "path": uid + ".wav"}, "text_normalized": f"Hello {spk}.",
                     "text_original": "x", "speaker_id": spk, "chapter_id": ch, "path": "x", "id": uid})
    p = tmp_path / "0.parquet"; pq.write_table(pa.Table.from_pylist(rows), p)
    monkeypatch.setattr(corpora, "hf_shards", lambda *a: [p.as_uri()])
    root = tmp_path / "data" / "LibriTTS_R"
    corpora.get_openslr(141, ["dev_clean.tar.gz"], tmp_path / "data", root / "dev-clean", to_flac=True)
    got = corpora.add_durations(corpora.libritts_rows(root, ["dev-clean"]))
    assert sorted(r["text"] for r in got) == ["Hello 19.", "Hello 84."]
    assert all(r["path"].endswith(".flac") and abs(r["duration"] - 0.1) < 1e-3 for r in got)
    assert sorted(x.name for x in (tmp_path / "data").iterdir()) == ["LibriTTS_R"]
