"""Run bhole-tts.ipynb on this PC without Jupyter: download LibriTTS-R, align with bhole_stt.pt, train the
acoustic model + vocoder (CPU settings from Cell 0), pack bhole_tts.pt, write samples, delete the audio.
    python tools/run_local_tts.py
Rerun the same command after a reboot: finished steps are skipped and both trainings resume."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_local  # noqa: E402  (reuses its notebook loader; nothing runs at import)

ROOT = run_local.ROOT


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(ROOT)
    run_local.load("bhole-tts.ipynb")
    run = run_local.run
    for name in ("# Cell 0", "# Cell 1", "# Cell 2", "# Cell 3", "# Cell 4"):
        run(name)
    from bhole import jobs
    g = run_local.g
    for d in (g["VOC_RUN"], g["TTS_RUN"]):  # vocoder pre-GAN finishes in hours, the acoustic model in days
        jobs.wait(d, "train", poll=300, quiet=True)
        print(jobs.status(d, "train", lines=3)["tail"], flush=True)
    if not (os.path.exists(g["TTS"]["out"]) and os.path.exists(g["VOC"]["out"])):
        sys.exit("training stopped without a model - see runs/bhole_tts/train.log and runs/bhole_voc/train.log")
    for name in ("# Cell 6", "# Cell 8", "# Cell CLEAN"):
        run(name)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
