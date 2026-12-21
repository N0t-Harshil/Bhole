"""Open TTS Leaderboard, English, run locally on BHOLE-TTS with the leaderboard's own scoring code.

Stage 1 (here): synthesize the 5 English sets tiny-voca and the other fixed-voice models are scored on, with one
BHOLE voice, into the leaderboard's manifest layout (benchmarks/results/tts/<model>/...).
    seed_tts tts/en 1088 | cv3 zero_shot/en 500 | minimax tts/en 100 | ztts2 clean/en 53 | gradium tts/en 500
Stage 2/3 (benchmarks/lb_tts_score.py): Qwen3-ASR-1.7B transcripts, UTMOS22 strong, then score_results.

    python benchmarks/lb_tts.py --tts weights/tts.pt --voice 0 --name bhole-tts-heart [--device cpu --threads 4]
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "benchmarks", "_deps")  # leaderboard code, judges, test sets (see benchmarks/README.md)
sys.path.insert(0, ROOT)
LB = os.path.join(DEPS, "data")


def texts():
    """(dataset_path, config, split, [(id, text)]) for every English set, ids as the source gives them."""
    import pandas as pd
    out = []
    rows = [ln.rstrip("\n").split("|") for ln in open(os.path.join(LB, "seedtts", "seedtts_testset", "en", "meta.lst"),
                                                      encoding="utf-8") if ln.strip()]
    out.append(("hf-audio/seed_tts_eval", "tts", "en", [(r[0], r[3]) for r in rows]))
    rows = [ln.rstrip("\n").split(" ", 1) for ln in open(os.path.join(LB, "cv3_eval", "text_en"), encoding="utf-8") if ln.strip()]
    out.append(("hf-audio/cv3_eval", "zero_shot", "en", [(r[0], r[1]) for r in rows]))
    for repo, cfg, path in [("hf-audio/minimax_eval", "tts", "minimax_eval/en.parquet"),
                            ("hf-audio/ztts2_eval_mini", "clean", "ztts2_eval_mini/clean_en.parquet"),
                            ("hf-audio/gradium-hard-sentences-202610", "tts", "gradium/en.parquet")]:
        d = pd.read_parquet(os.path.join(LB, path), columns=["id", "text"])
        out.append((repo, cfg, "en", list(zip(d["id"].astype(str), d["text"]))))
    return out


def main(a):
    import soundfile as sf
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from bhole.tts import load_tts, speak
    ac, voc, _ = load_tts(os.path.join(ROOT, a.tts), a.device)
    model_dir = os.path.join(ROOT, "benchmarks", "results", "tts", a.name)
    for repo, cfg, split, items in texts():
        if a.only and a.only not in repo:
            continue
        ds = repo.replace("/", "-")
        sub = f"{ds}_{cfg}_{split}"
        os.makedirs(os.path.join(model_dir, sub), exist_ok=True)
        man = os.path.join(model_dir, f"MODEL_{a.name}_DATASET_{ds}_{cfg}_{split}.jsonl")
        with open(man, "w", encoding="utf-8") as f:
            t0 = time.time()
            for i, (uid, text) in enumerate(items):
                s = time.perf_counter()
                try:
                    wav = speak(ac, voc, text, a.voice, device=a.device).numpy()
                except Exception as e:  # nothing pronounceable: silence, as the leaderboard backends do
                    print(f"  silence for {uid}: {e}", flush=True)
                    wav = torch.zeros(2400).numpy()
                el = time.perf_counter() - s
                rel = f"{sub}/{i:05d}.wav"
                sf.write(os.path.join(model_dir, rel), wav, 24000)
                f.write(json.dumps({"audio_filepath": rel, "duration": len(wav) / 24000, "time": el, "text": text,
                                    "pred_text": ""}, ensure_ascii=False) + "\n")
        print(f"{sub}: {len(items)} clips in {time.time() - t0:.0f}s -> {man}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tts", default="bhole_tts.pt")
    p.add_argument("--voice", type=int, default=106)
    p.add_argument("--name", default="bhole-tts")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--only", default="")
    main(p.parse_args())
