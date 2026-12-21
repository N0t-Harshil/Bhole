"""Teacher relabel (tiny-voca idea for STT): Qwen3-ASR-1.7B re-transcribes noisy-label training audio.
    python recipes/relabel_stt.py peoples [--device cuda --batch 16 --limit N]
-> data/stt_extra/<set>_qwen.jsonl: original rows + "teacher" (normalised like our labels). Resumable."""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "runs", "judge_pkgs"), ROOT]; os.chdir(ROOT)
os.environ.update(USE_HUB_KERNELS="0", HF_HUB_OFFLINE="1")
import soundfile as sf
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor
from bhole.text import normalize
from bhole.verbalize import verbalize

p = argparse.ArgumentParser(); p.add_argument("set"); p.add_argument("--device", default="cuda")
p.add_argument("--batch", type=int, default=16); p.add_argument("--limit", type=int, default=0)
p.add_argument("--out"); p.add_argument("--max_seconds", type=float, default=400.0, help="audio seconds per batch")
a = p.parse_args()
if a.set.endswith(".jsonl"):
    src, dst = a.set, a.out
else:
    src, dst = f"data/stt_extra/{a.set}.jsonl", a.out or f"data/stt_extra/{a.set}_qwen.jsonl"
rows = [json.loads(l) for l in open(src, encoding="utf-8")]
rows.sort(key=lambda r: r["duration"])  # similar lengths per batch: less padding
if a.limit: rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
done = {json.loads(l)["path"] for l in open(dst, encoding="utf-8")} if os.path.exists(dst) else set()
todo = [r for r in rows if r["path"] not in done]
print(f"{a.set}: {len(rows)} rows, {len(done)} done, {len(todo)} to go", flush=True)
Q = os.path.join(ROOT, "runs", "Qwen3-ASR-1.7B-hf")
proc = AutoProcessor.from_pretrained(Q)
dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
model = AutoModelForMultimodalLM.from_pretrained(Q, dtype=dtype, device_map=a.device).eval()
t0, n = time.time(), 0
batches, cur = [], []  # by audio seconds: short AMI clips share big batches
for r in todo:
    if cur and (len(cur) >= a.batch * 4 or (len(cur) + 1) * r["duration"] > a.max_seconds):
        batches.append(cur); cur = []
    cur.append(r)
if cur: batches.append(cur)
with open(dst, "a", encoding="utf-8") as f:
    for bi, chunk in enumerate(batches):
        speech = [sf.read(r["path"], dtype="float32")[0] for r in chunk]  # files are 16 kHz mono
        with torch.no_grad():
            inp = proc.apply_transcription_request(speech, language=["en"] * len(speech)).to(model.device, model.dtype)
            out = model.generate(**inp, max_new_tokens=256, do_sample=False)
        texts = proc.decode(out[:, inp["input_ids"].shape[1]:], return_format="transcription_only")
        for r, t in zip(chunk, texts):
            f.write(json.dumps(dict(r, teacher=normalize(verbalize(t.lower())), teacher_raw=t), ensure_ascii=False) + "\n")
        f.flush(); n += len(chunk)
        if bi % 50 == 0:
            el = time.time() - t0
            print(f"{n}/{len(todo)} | {sum(r['duration'] for r in chunk) / len(chunk):.1f}s clips | {n / el:.2f} clips/s", flush=True)
print("RELABEL DONE", flush=True)
