"""pyin F0 for every clip of a manifest (tiny-voca's extractor): writes <wav>.f0.npy = (T, 2) float32
[log Hz (0 where unvoiced), voiced 0/1], T = samples // 256 + 1. Resumable.
    python recipes/f0_pyin.py data/kokoro2/train.jsonl data/kokoro2/dev.jsonl [--procs 20]"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np


def one(path):
    out = path[:-4] + ".f0.npy"
    if os.path.exists(out):
        return 0
    import librosa, soundfile as sf
    w, sr = sf.read(path, dtype="float32")
    f0, vf, _ = librosa.pyin(w, fmin=50.0, fmax=600.0, sr=sr, frame_length=1024, hop_length=256, center=True,
                             pad_mode="constant")
    T = len(w) // 256 + 1
    lf = np.where(vf, np.log(np.maximum(np.nan_to_num(f0, nan=200.0), 1.0)), 0.0)[:T]
    a = np.zeros((T, 2), np.float32)
    a[: len(lf), 0], a[: len(lf), 1] = lf, vf[:T]
    np.save(out, a)
    return 1


if __name__ == "__main__":
    procs = int(sys.argv[sys.argv.index("--procs") + 1]) if "--procs" in sys.argv else 20
    paths = []
    for m in [a for a in sys.argv[1:] if a.endswith(".jsonl")]:
        paths += [json.loads(l)["path"] for l in open(m, encoding="utf-8")]
    t0, n = time.time(), 0
    with Pool(procs) as pool:
        for i, d in enumerate(pool.imap_unordered(one, paths, chunksize=8)):
            n += d
            if i % 1000 == 0:
                print(f"{i}/{len(paths)} new {n} {time.time() - t0:.0f}s", flush=True)
    print("DONE", len(paths), flush=True)
