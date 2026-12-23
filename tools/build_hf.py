"""Stage the Hugging Face model repo in dist/hf: model card, weights, and only the code needed to run them.
Run from the repo root: python tools/build_hf.py, then: hf upload N0t-Harshil/BHOLE dist/hf ."""
import json
import pathlib
import shutil
import subprocess

import soundfile as sf

from bhole.onnx_tts import OnnxTTS

OUT, RENDERS = pathlib.Path("dist/hf"), "video/bhole-launch/renders"
RUNTIME = "__init__ audio block cli g2p lm nlm onnx_tts stt text tts tts2 verbalize vocoder".split()
SAY = '''"""python say.py "Hello there." [--voice heart|fenrir] [--speed 1.0] [--out hello.wav]"""
import argparse
import pathlib

import soundfile as sf

from bhole.onnx_tts import OnnxTTS

p = argparse.ArgumentParser()
p.add_argument("text")
p.add_argument("--voice", choices=["heart", "fenrir"], default="heart")
p.add_argument("--speed", type=float, default=1.0)
p.add_argument("--out", default="hello.wav")
a = p.parse_args()
wav = OnnxTTS(pathlib.Path(__file__).parent / "tts_onnx").say(a.text, ["heart", "fenrir"].index(a.voice), a.speed)
sf.write(a.out, wav, 24000)
print(f"wrote {a.out} ({len(wav) / 24000:.1f} s)")
'''

shutil.rmtree(OUT, ignore_errors=True)
for d in ("bhole", "media", "samples"):
    (OUT / d).mkdir(parents=True)
for m in RUNTIME:
    shutil.copy(f"bhole/{m}.py", OUT / "bhole")
for f in ("LICENSE", "NOTICE", "weights/tts.pt", "weights/stt.pt"):
    shutil.copy(f, OUT)
shutil.copytree("weights/tts_onnx", OUT / "tts_onnx")
shutil.copy("docs/HF_MODEL_CARD.md", OUT / "README.md")
# the Hub counts a download when config.json is fetched, so without this file it shows 0
(OUT / "config.json").write_text(json.dumps({
    "name": "BHOLE", "language": "en", "sample_rate": 24000, "voices": ["heart", "fenrir"],
    "tts": {"parameters": 4_980_000, "g2p_parameters": 830_000, "pytorch": "tts.pt", "onnx": "tts_onnx"},
    "stt": {"parameters": 10_110_000, "pytorch": "stt.pt", "sample_rate": 16000}}, indent=2) + "\n", encoding="utf-8")
shutil.copy(f"{RENDERS}/bhole-launch-v4-16x9.mp4", OUT / "media/bhole_launch.mp4")
shutil.copy(f"{RENDERS}/bhole-update-16x9.mp4", OUT / "media/bhole_update.mp4")
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "9", "-i", str(OUT / "media/bhole_update.mp4"), "-frames:v", "1", "-q:v", "2", str(OUT / "media/cover.jpg")], check=True)
(OUT / "say.py").write_text(SAY, encoding="utf-8")
tts = OnnxTTS("weights/tts_onnx")
for i, v in enumerate(("heart", "fenrir")):
    text = f"Hi, I'm {v.capitalize()}, one of the two voices in this tiny model. Everything you hear was made on a laptop, with no internet at all."
    sf.write(OUT / f"samples/{v}.wav", tts.say(text, i), 24000)
print("staged", OUT, f"{sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file()) / 1e6:.0f} MB")
