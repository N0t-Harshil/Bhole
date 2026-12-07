"""Re-tune the LM weights for bhole_stt.pt: re-download dev/test-clean (~1 min), run Cells 9-10, delete the audio.
    python tools/retune_lm.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_local as rl  # noqa: E402  (loads the notebook cells; nothing runs at import)

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    os.chdir(rl.ROOT)
    rl.run("# Cell 0")
    rl.g["RUN_DIR"] = os.path.join(rl.ROOT, "runs", f"bhole_stt_s{len(rl.STAGES)}")  # where run_local trained bhole_stt.pt
    rl.download(rl.g["EVAL_SETS"])
    for name in ("# Cell 9", "# Cell 10", "# Cell CLEAN"):
        rl.run(name)
