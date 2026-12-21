"""Open ASR Leaderboard (English short-form) run locally on BHOLE-STT, scored with the leaderboard's own code
(benchmarks/_deps/open_asr_leaderboard: EnglishTextNormalizer + kaldialign WER, refs empty after normalization dropped,
as run_eval.py does). 8 sets: ami, earnings22, gigaspeech, librispeech test.clean/test.other, spgispeech,
tedlium (from the revision before its removal), voxpopuli. Average = mean of the 8 WERs.
    python benchmarks/lb_asr.py --stt weights/stt.pt --name bhole-stt-lm [--clm] [--device cuda] [--only librispeech]
Writes benchmarks/results/stt/<name>/<set>.jsonl (resumable) and benchmarks/results/stt/<name>/scores.json.
"""
import argparse
import glob
import io
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "benchmarks", "_deps")  # leaderboard code, judges, test sets (see benchmarks/README.md)
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(DEPS, "open_asr_leaderboard"))
DATA = os.path.join(DEPS, "data", "open-asr-leaderboard")
SETS = [("ami", "ami/test-*.parquet"), ("earnings22", "earnings22/test-*.parquet"),
        ("gigaspeech", "gigaspeech/test-*.parquet"), ("librispeech_test.clean", "librispeech/test.clean-*.parquet"),
        ("librispeech_test.other", "librispeech/test.other-*.parquet"), ("spgispeech", "spgispeech/test-*.parquet"),
        ("tedlium", "tedlium/test-*.parquet"), ("voxpopuli", "voxpopuli/test-*.parquet")]


def rows(pattern):
    import pyarrow.parquet as pq
    for path in sorted(glob.glob(os.path.join(DATA, pattern))):
        f = pq.ParquetFile(path)
        for g in range(f.num_row_groups):
            for r in f.read_row_group(g, columns=["audio", "text", "id"]).to_pylist():
                yield r


def main(a):
    import soundfile as sf
    import torch
    import torchaudio
    from normalizer import data_utils, eval_utils
    from bhole.stt import load_stt, transcribe
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    stt, fe = load_stt(os.path.join(ROOT, a.stt), a.device)
    dec = None
    if a.clm:  # built-in character LM stored inside the STT file
        from bhole.stt import load_decoder
        dec = load_decoder(os.path.join(ROOT, a.stt), beam=a.beam)
    elif a.lm:
        from bhole.lm import BeamDecoder, WordLM
        dec = BeamDecoder(WordLM.load(os.path.join(ROOT, a.lm_path)), beam=a.beam)
    out_dir = os.path.join(ROOT, "benchmarks", "results", "stt", a.name)
    os.makedirs(out_dir, exist_ok=True)
    scores = {}
    for name, pattern in SETS:
        if a.only and a.only not in name:
            continue
        man = os.path.join(out_dir, f"{name}.jsonl")
        done = {}
        if os.path.exists(man):
            done = {d["id"]: d for d in map(json.loads, open(man, encoding="utf-8"))}
        f = open(man, "a", encoding="utf-8")
        n0, t0 = len(done), time.time()
        for r in rows(pattern):
            if r["id"] in done or not data_utils.is_target_text_in_range(data_utils.normalizer(r["text"])):
                continue  # run_eval.py drops references that normalize to nothing
            wav, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32", always_2d=True)
            wav = torch.from_numpy(wav.mean(1))
            if sr != 16000:
                wav = torchaudio.functional.resample(wav, sr, 16000)
            s = time.perf_counter()
            hyp = transcribe(stt, fe, wav, a.device, decoder=dec)
            if a.device.startswith("cuda"):
                torch.cuda.synchronize()
            d = {"id": r["id"], "text": r["text"], "pred_text": hyp, "time": time.perf_counter() - s,
                 "duration": len(wav) / 16000}
            done[r["id"]] = d
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
            if len(done) % 500 == 0:
                f.flush()
                print(f"  {name}: {len(done)} done, {time.time() - t0:.0f}s", flush=True)
        f.close()
        sc = eval_utils.score_manifests([list(done.values())], "en", num_workers=4)[0]
        scores[name] = sc
        print(f"{name}: WER {sc['wer']} | RTFx {sc['rtfx']:.0f} | {len(done)} utts ({len(done) - n0} new)", flush=True)
    old = os.path.join(out_dir, "scores.json")
    if os.path.exists(old):
        scores = {**json.load(open(old)), **scores}
    if all(n in scores for n, _ in SETS):
        scores["average_wer"] = round(sum(scores[n]["wer"] for n, _ in SETS) / len(SETS), 2)
        tot_a = sum(scores[n]["audio_length"] for n, _ in SETS)
        tot_t = sum(scores[n]["inference_time"] for n, _ in SETS)
        scores["rtfx"] = round(tot_a / tot_t, 1)
        print(f"AVERAGE WER {scores['average_wer']} | RTFx {scores['rtfx']} ({a.device})", flush=True)
    json.dump(scores, open(old, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stt", default="bhole_stt.pt")
    p.add_argument("--name", default="bhole-stt")
    p.add_argument("--lm", action="store_true")
    p.add_argument("--clm", action="store_true", help="use the STT file's built-in character LM")
    p.add_argument("--lm_path", default="bhole_lm.npz")
    p.add_argument("--beam", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--only", default="")
    main(p.parse_args())
