"""Download and index the public corpora (LibriSpeech for STT, LibriTTS-R for TTS)."""
import glob
import io
import os
import shutil
import tarfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OPENSLR_MIRRORS = ["https://www.openslr.org/resources", "https://openslr.elda.org/resources"]
MOUNTED_ROOTS = ["/kaggle/input"]  # read-only corpora already on the machine (Kaggle datasets)


def find_mounted(name: str, marker: str, depth: int = 5):
    """A folder called `name` under MOUNTED_ROOTS that contains `marker` files (e.g. "*/*/*.trans.txt")."""
    for root in MOUNTED_ROOTS:
        for d in range(depth):
            for p in sorted(glob.glob(os.path.join(root, *["*"] * d, name))):
                if next(Path(p).glob(marker), None):
                    return Path(p)
    return None


HF_LIBRISPEECH = "https://huggingface.co/datasets/openslr/librispeech_asr"
HF_SPLITS = {"train-clean-100": "train.clean.100", "train-clean-360": "train.clean.360",
             "train-other-500": "train.other.500", "dev-clean": "validation.clean", "dev-other": "validation.other",
             "test-clean": "test.clean", "test-other": "test.other"}


HF_LIBRITTS_R = "https://huggingface.co/datasets/mythicinfinity/libritts_r"
HF_TTS_SPLITS = {"train-clean-100": "train.clean.100", "train-clean-360": "train.clean.360",
                 "train-other-500": "train.other.500", "dev-clean": "dev.clean", "dev-other": "dev.other",
                 "test-clean": "test.clean", "test-other": "test.other"}


def hf_shards(split: str, repo: str = HF_LIBRISPEECH, folder: str = "all") -> list:
    import json
    with urllib.request.urlopen(f"{repo.replace('/datasets/', '/api/datasets/')}/tree/main/{folder}/{split}",
                                timeout=60) as r:
        return sorted(f"{repo}/resolve/main/{x['path']}" for x in json.load(r) if x["path"].endswith(".parquet"))


def get_libritts_r_hf(sub: str, data_dir, to_flac: bool = True) -> None:
    """LibriTTS_R/<sub>/<spk>/<chapter>/<id>.flac + <id>.normalized.txt (the openslr layout), from the Hugging
    Face parquet copy one shard at a time. to_flac stores the 24 kHz wav losslessly as FLAC."""
    import pyarrow.parquet as pq
    data_dir = Path(data_dir)
    tmp = data_dir / f".unpack_hf_tts_{sub}"
    shutil.rmtree(tmp, ignore_errors=True)
    shards = hf_shards(HF_TTS_SPLITS[sub], HF_LIBRITTS_R, "data")
    for k, url in enumerate(shards):
        print(f"{sub}: shard {k + 1}/{len(shards)}", flush=True)
        shard = fetch([url] * 3, tmp / "shard.parquet")
        with ThreadPoolExecutor(4) as ex:
            jobs = []
            for b in pq.ParquetFile(shard).iter_batches(64, columns=["audio", "text_normalized", "speaker_id",
                                                                      "chapter_id", "id"]):
                for r in b.to_pylist():
                    d = tmp / "LibriTTS_R" / sub / str(r["speaker_id"]) / str(r["chapter_id"])
                    d.mkdir(parents=True, exist_ok=True)
                    (d / f"{r['id']}.normalized.txt").write_text(r["text_normalized"], encoding="utf-8")
                    audio = r["audio"]["bytes"]
                    if to_flac:
                        jobs.append(ex.submit(_wav_to_flac, audio, d / f"{r['id']}.flac"))
                    else:
                        (d / f"{r['id']}.wav").write_bytes(audio)
            for j in jobs:
                j.result()
        shard.unlink()
    _merge(tmp, data_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    if not (data_dir / "LibriTTS_R" / sub).exists():
        raise RuntimeError(f"no data for {sub}")


def get_librispeech_hf(sub: str, data_dir) -> None:
    """LibriSpeech/<sub> exactly as openslr ships it (original FLAC + <spk>-<chapter>.trans.txt), built from the
    Hugging Face parquet copy one shard at a time, so only one ~0.5 GB shard is ever extra on disk."""
    import pyarrow.parquet as pq
    data_dir = Path(data_dir)
    tmp = data_dir / f".unpack_hf_{sub}"
    shutil.rmtree(tmp, ignore_errors=True)
    shards = hf_shards(HF_SPLITS[sub])
    for k, url in enumerate(shards):
        print(f"{sub}: shard {k + 1}/{len(shards)}", flush=True)
        shard = fetch([url] * 3, tmp / "shard.parquet")  # 3 tries
        trans = {}
        for b in pq.ParquetFile(shard).iter_batches(256, columns=["audio", "text", "speaker_id", "chapter_id", "id"]):
            for r in b.to_pylist():
                d = tmp / "LibriSpeech" / sub / str(r["speaker_id"]) / str(r["chapter_id"])
                d.mkdir(parents=True, exist_ok=True)
                (d / f"{r['id']}.flac").write_bytes(r["audio"]["bytes"])
                trans.setdefault(d, []).append(f"{r['id']} {r['text']}\n")
        for d, lines in trans.items():  # a chapter can span two shards: append
            with open(d / f"{d.parent.name}-{d.name}.trans.txt", "a", encoding="utf-8") as f:
                f.writelines(lines)
        shard.unlink()
    _merge(tmp, data_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    if not (data_dir / "LibriSpeech" / sub).exists():
        raise RuntimeError(f"no data for {sub}")


def fetch(urls, dest) -> Path:
    """Download the first URL that works to `dest` (via dest.part, so partial files never look done)."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for url in urls:
        try:
            print(f"downloading {url}", flush=True)
            last = [-1]

            def hook(n, bs, total):
                pct = int(n * bs * 100 / total) if total > 0 else 0
                if pct // 10 != last[0]:
                    last[0] = pct // 10
                    print(f"  {min(pct, 100)}%", end="", flush=True)

            urllib.request.urlretrieve(url, str(part), hook)
            print(flush=True)
            part.rename(dest)
            return dest
        except Exception as e:  # try the next mirror
            print(f"\n  failed: {e}", flush=True)
    raise RuntimeError(f"could not download {dest.name}")


def extract(archive, into) -> None:
    print(f"extracting {Path(archive).name} ...", flush=True)
    with tarfile.open(archive) as tf:
        try:
            tf.extractall(path=str(into), filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(path=str(into))


def _wav_to_flac(data: bytes, out: Path) -> None:
    import soundfile as sf
    with sf.SoundFile(io.BytesIO(data)) as f:
        sub, sr, x = f.subtype, f.samplerate, f.read(dtype="int32")
    sf.write(str(out), x, sr, format="FLAC", subtype=sub if sub in ("PCM_16", "PCM_24") else "PCM_24")


def _unpack(tf, into: Path, to_flac: bool) -> None:
    """Stream members of an open tarfile into `into`; .wav -> lossless .flac when to_flac."""
    with ThreadPoolExecutor(4) as ex:
        pending = []
        for n, m in enumerate(tf):
            name = Path(m.name)
            if m.isdir() or not m.isfile() or name.is_absolute() or ".." in name.parts:
                continue
            out = into / name
            out.parent.mkdir(parents=True, exist_ok=True)
            data = tf.extractfile(m).read()
            if to_flac and name.suffix.lower() == ".wav":
                pending.append(ex.submit(_wav_to_flac, data, out.with_suffix(".flac")))
                if len(pending) >= 64:
                    for f in pending:
                        f.result()
                    pending = []
            else:
                out.write_bytes(data)
            if n % 20000 == 0 and n:
                print(f"  {n} files", flush=True)
        for f in pending:
            f.result()


def _merge(src: Path, dst: Path) -> None:
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir() and target.is_dir():
            _merge(item, target)
        elif not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(item), str(target))


def get_openslr(resource: int, filenames, data_dir, extracted: Path, to_flac: bool = False,
                marker: str = None) -> None:
    """Skip if `extracted` exists; else download (any of `filenames` spellings) and unpack while downloading,
    so the archive never sits on disk. to_flac stores .wav audio as lossless FLAC (about 40% smaller).
    marker: if a folder with that name and such files is mounted (find_mounted), link it instead."""
    if Path(extracted).exists():
        print(f"have {extracted}")
        return
    hit = find_mounted(Path(extracted).name, marker) if marker else None
    if hit:  # no download: link the mounted copy
        Path(extracted).parent.mkdir(parents=True, exist_ok=True)
        Path(extracted).symlink_to(hit, target_is_directory=True)
        print(f"using mounted {hit}")
        return
    local = (Path(data_dir) / filenames[0]).exists()  # an archive already on disk beats any download
    if not local and resource == 12 and Path(extracted).name in HF_SPLITS:  # LibriSpeech: Hugging Face is far faster
        try:
            return get_librispeech_hf(Path(extracted).name, data_dir)
        except Exception as e:
            print(f"  Hugging Face failed ({e}); trying openslr", flush=True)
    if not local and resource == 141 and Path(extracted).name in HF_TTS_SPLITS:  # LibriTTS-R: Hugging Face too
        try:
            return get_libritts_r_hf(Path(extracted).name, data_dir, to_flac)
        except Exception as e:
            print(f"  Hugging Face failed ({e}); trying openslr", flush=True)
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = data_dir / f".unpack_{filenames[0]}"
    archive = data_dir / filenames[0]
    if archive.exists():  # downloaded by an older version: unpack the local file
        sources = [("file", archive)]
    else:
        sources = [("url", f"{m}/{resource}/{fn}") for fn in filenames for m in OPENSLR_MIRRORS]
    for kind, src in sources:
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            print(f"{'unpacking' if kind == 'file' else 'streaming'} {src}", flush=True)
            if kind == "file":
                with tarfile.open(src, "r|*") as tf:
                    _unpack(tf, tmp, to_flac)
            else:
                with urllib.request.urlopen(src, timeout=60) as resp:
                    size = int(resp.headers.get("Content-Length") or 0)
                    need, free = size * (0.75 if to_flac else 1.05), shutil.disk_usage(data_dir).free
                    print(f"  archive {size / 1e9:.1f} GB -> needs ~{need / 1e9:.1f} GB, free {free / 1e9:.1f} GB", flush=True)
                    if need > free:
                        raise SystemExit(f"not enough disk for {filenames[0]}: need ~{need / 1e9:.0f} GB, "
                                         f"free {free / 1e9:.0f} GB - delete old .tar.gz/.part files in {data_dir}")
                    with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                        _unpack(tf, tmp, to_flac)
            _merge(tmp, data_dir)
            shutil.rmtree(tmp, ignore_errors=True)
            if not Path(extracted).exists():
                raise RuntimeError(f"{src} did not contain {extracted}")
            if kind == "file":
                archive.unlink()
            return
        except SystemExit:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        except Exception as e:  # try the next mirror / spelling
            print(f"  failed: {e}", flush=True)
            shutil.rmtree(tmp, ignore_errors=True)
    raise RuntimeError(f"could not get {filenames[0]}")


def librispeech_rows(root, subsets) -> list[dict]:
    rows = []
    for sub in subsets:
        for tr in sorted((Path(root) / sub).rglob("*.trans.txt")):
            for line in tr.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                uid, text = line.split(" ", 1)
                rows.append({"path": str(tr.parent / f"{uid}.flac"), "text": text.strip(),
                             "speaker": uid.split("-")[0]})
    return rows


def libritts_rows(root, subsets) -> list[dict]:
    rows = []
    for sub in subsets:
        audio = [*(Path(root) / sub).rglob("*.wav"), *(Path(root) / sub).rglob("*.flac")]
        for wav in sorted(audio):
            txt = wav.with_name(wav.stem + ".normalized.txt")
            if not txt.exists():
                continue
            rows.append({"path": str(wav), "text": txt.read_text(encoding="utf-8").strip(),
                         "speaker": wav.name.split("_")[0]})
    return rows


def add_durations(rows, threads: int = 16) -> list[dict]:
    import soundfile as sf

    def one(r):
        try:
            return {**r, "duration": round(sf.info(r["path"]).duration, 3)}
        except Exception:
            return None

    with ThreadPoolExecutor(threads) as ex:
        return [r for r in ex.map(one, rows) if r]


def speaker_genders(root) -> dict:
    """Read SPEAKERS.txt / speakers.tsv style files ('id | sex | ...' or tab separated) if present."""
    out = {}
    for name in ("SPEAKERS.txt", "SPEAKERS.TXT", "speakers.tsv"):
        for p in Path(root).rglob(name) if Path(root).exists() else []:
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip() or line.startswith(";") or line.upper().startswith("READER"):
                    continue
                parts = [x.strip() for x in (line.split("|") if "|" in line else line.split("\t"))]
                if len(parts) >= 2 and parts[1] in ("F", "M"):
                    out[parts[0]] = parts[1]
    return out
