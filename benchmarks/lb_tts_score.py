"""Stages 2-3 of the local Open TTS Leaderboard run (see benchmarks/lb_tts.py), using the leaderboard's own code from
benchmarks/_deps/open-tts-leaderboard: Qwen3-ASR-1.7B transcripts (transformers/transcribe.py), UTMOS22 strong (their
score_manifest, model built from the reviewed SpeechMOS clone + the hash-checked checkpoint), then score_results.
    python benchmarks/lb_tts_score.py bhole-tts-heart [--device cuda]
Deviation from the hosted run: ZTTS2 is transcribed with the leaderboard profile (same Qwen3-ASR, English hint,
no loop-guard retry), since its pinned revision would need a hub download.
"""
import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS = os.path.join(ROOT, "benchmarks", "_deps")  # leaderboard code, judges, test sets (see benchmarks/README.md)
LBR = os.path.join(DEPS, "open-tts-leaderboard")
PKGS = os.path.join(DEPS, "judge_pkgs")
QWEN = os.path.join(DEPS, "Qwen3-ASR-1.7B-hf")
UTMOS_CKPT = os.path.join(DEPS, "utmos22", "utmos22_strong_step7459_v1.pt")


def main(a):
    model_dir = os.path.join(ROOT, "benchmarks", "results", "tts", a.name)
    mans = sorted(glob.glob(os.path.join(model_dir, "MODEL_*.jsonl")))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([PKGS, LBR]), USE_HUB_KERNELS="0", HF_HUB_OFFLINE="1")
    if not a.skip_asr:
        for m in mans:
            subprocess.run([sys.executable, os.path.join(LBR, "transformers", "transcribe.py"), "--manifest_path", m,
                            "--asr_model_id", QWEN, "--asr_language", "en", "--device", a.device,
                            "--asr_batch_size", str(a.batch)], env=env, check=True)
    if not a.skip_utmos:
        sys.path[:0] = [PKGS, os.path.join(DEPS, "SpeechMOS"), os.path.join(LBR, "transformers")]
        import torch
        from speechmos.utmos22.strong.model import UTMOS22Strong
        import score_utmos
        model = UTMOS22Strong()
        model.load_state_dict(torch.load(UTMOS_CKPT, map_location="cpu", weights_only=True))
        model = model.to(a.device).eval()
        ns = argparse.Namespace(max_rows=-1, overwrite=False, save_every=100, max_audio_seconds=30.0,
                                device=a.device, output_dir=None)
        for m in mans:
            score_utmos.score_manifest(model, m, ns)
    subprocess.run([sys.executable, os.path.join(LBR, "scripts", "score_model.py"), "--model_id", a.name,
                    "--results_dir", os.path.dirname(model_dir), "--language", "en", "--no_sync"], env=env, check=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--skip_asr", action="store_true")
    p.add_argument("--skip_utmos", action="store_true")
    main(p.parse_args())
