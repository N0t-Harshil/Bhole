"""Speed / footprint benchmark for a packed BHOLE TTS file, on every 5th sentence of the 4 leaderboard sets (batch size 1).

    python benchmarks/tts_speed.py weights/tts.pt [--device cpu] [--threads 1 4 8] [--voice 0]

Reports per setting: RTFx (audio s / compute s), TTFA median and p95 (BHOLE is non-streaming, so TTFA = full
generation time, as the leaderboard's probe defines it), and also: params, file size, peak RSS (CPU) or peak VRAM.
Discards the first 3 sentences as warm-up (leaderboard WARMUP_DISCARD).
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def rss_peak_mb():
    try:
        import psutil
        p = psutil.Process()
        return getattr(p.memory_info(), "peak_wset", p.memory_info().rss) / 2 ** 20
    except Exception:
        return float("nan")


def main(a):
    import numpy as np
    import torch
    torch.set_grad_enabled(False)
    from bhole.tts import load_tts, speak
    import glob
    texts = []
    for m in sorted(glob.glob(os.path.join(ROOT, "benchmarks", "results", "tts", "bhole-tts-heart", "MODEL_*.jsonl"))):
        if "gradium" not in m:  # the 4 published sets; every 5th sentence keeps the run short
            texts += [json.loads(l)["text"] for l in open(m, encoding="utf-8")][::5]
    out = {"file": a.tts, "file_mb": round(os.path.getsize(a.tts) / 2 ** 20, 2), "device": a.device,
           "sentences": len(texts), "runs": []}
    for th in (a.threads if a.device == "cpu" else [0]):
        if th:
            torch.set_num_threads(th)
        ac, voc, _ = load_tts(a.tts, a.device)
        mod = ac.model if hasattr(ac, "model") else ac
        out["params_m"] = round(sum(p.numel() for p in mod.parameters()) / 1e6, 3)
        if a.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        times, durs = [], []
        for i, t in enumerate(texts):
            s = time.perf_counter()
            w = speak(ac, voc, t, a.voice, device=a.device)
            if a.device == "cuda":
                torch.cuda.synchronize()
            el = time.perf_counter() - s
            if i >= 3:
                times.append(el)
                durs.append(len(w) / 24000)
        times, durs = np.array(times), np.array(durs)
        r = {"threads": th or None, "rtfx": round(durs.sum() / times.sum(), 1),
             "ttfa_ms_median": round(float(np.median(times)) * 1000, 1),
             "ttfa_ms_p95": round(float(np.percentile(times, 95)) * 1000, 1),
             "audio_s": round(float(durs.sum()), 1)}
        r["peak_mem_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if a.device == "cuda" else round(rss_peak_mb(), 1)
        out["runs"].append(r)
        print(json.dumps(r), flush=True)
    print(json.dumps(out))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--voice", type=int, default=0)
    p.add_argument("--out", default="")
    main(p.parse_args())
