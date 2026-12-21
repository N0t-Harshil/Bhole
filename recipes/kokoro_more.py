"""2-voice TTS data: af_heart + am_fenrir, ~24 h each, from Kokoro with OUR phonemes and Kokoro's durations.
    python recipes/kokoro_more.py [--hours 24] [--device cuda]
Keeps the existing heart/fenrir clips of data/kokoro_ph, adds new ones from unused LibriTTS-R sentences and the
aoede/puck sentences (never the dev sentences), and writes data/kokoro2/{train,dev}.jsonl + speakers.json with
spk 0 = af_heart, 1 = am_fenrir. Resumable. All Kokoro files stay inside the project."""
import argparse, glob, json, os, random, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.update(HF_HOME=os.path.join(ROOT, "runs", "hf_cache"), HF_HUB_OFFLINE="1")
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "runs", "kokoro_pkgs"))
import soundfile as sf, torch
from kokoro import KModel
from bhole.g2p import build_g2p

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda"); p.add_argument("--hours", type=float, default=24.0)
p.add_argument("--heart", type=float, default=None); p.add_argument("--fenrir", type=float, default=None)
p.add_argument("--threads", type=int, default=0)
a = p.parse_args()
VOICES = ["af_heart", "am_fenrir"]
TARGET = {"af_heart": a.heart or a.hours, "am_fenrir": a.fenrir or a.hours}  # hours per voice
if a.threads: torch.set_num_threads(a.threads)
OUT = os.path.join("data", "kokoro2"); os.makedirs(OUT, exist_ok=True)
rd = lambda f: [json.loads(l) for l in open(f, encoding="utf-8")]
json.dump([{"id": i, "name": v} for i, v in enumerate(VOICES)], open(os.path.join(OUT, "speakers.json"), "w"), indent=1)

old = rd("data/kokoro_ph/train.jsonl"); dev_old = rd("data/kokoro_ph/dev.jsonl")
with open(os.path.join(OUT, "dev.jsonl"), "w", encoding="utf-8") as f:
    for r in dev_old:
        if r["speaker"] in VOICES:
            f.write(json.dumps({**r, "spk": VOICES.index(r["speaker"])}, ensure_ascii=False) + "\n")
dev_texts = {r["text"] for r in rd("features_kokoro/dev.jsonl")} | {r["text"] for r in dev_old}
said = {v: {r["text"] for r in old if r["speaker"] == v} for v in VOICES}

pool = set()
for fn in glob.glob("data/LibriTTS_R/**/*.normalized.txt", recursive=True):
    t = open(fn, encoding="utf-8").read().strip()
    if 4 <= len(t.split()) <= 50 and len(t) <= 300:
        pool.add(t)
pool |= {r["text"] for r in old}
pool -= dev_texts
pool = sorted(pool); random.Random(1216).shuffle(pool)

man = os.path.join(OUT, "train.jsonl")
rows = rd(man) if os.path.exists(man) else []
if not rows:  # start with the existing clips of the two voices
    rows = [{**r, "spk": VOICES.index(r["speaker"])} for r in old if r["speaker"] in VOICES]
    with open(man, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
hours = {v: sum(r["duration"] for r in rows if r["speaker"] == v) / 3600 for v in VOICES}
for r in rows:
    said[r["speaker"]].add(r["text"])
print("have", {v: round(h, 2) for v, h in hours.items()}, "| pool", len(pool), flush=True)

M = os.path.join(ROOT, "runs", "kokoro_model")
model = KModel(repo_id="hexgrad/Kokoro-82M", config=os.path.join(M, "config.json"),
               model=os.path.join(M, "kokoro-v1_0.pth")).to(a.device).eval()
g2p = build_g2p(torch.load("runs/g2p/g2p.pt", map_location="cpu", weights_only=False), a.device)
packs = {v: torch.load(os.path.join(M, "voices", f"{v}.pt"), weights_only=True).to(a.device) for v in VOICES}
n = {v: sum(1 for r in rows if r["speaker"] == v and "more_" in r["path"]) for v in VOICES}
skipped = 0
with open(man, "a", encoding="utf-8") as f:
    for t in pool * 2:  # each sentence goes to the voice with fewer hours that has not said it; 2nd pass fills up
        if all(hours[x] >= TARGET[x] for x in VOICES):
            break
        free = [x for x in VOICES if hours[x] < TARGET[x] and t not in said[x]]
        if not free:
            continue
        v = min(free, key=lambda x: hours[x] / TARGET[x])
        ps = g2p.phonemize(t)
        if not ps or len(ps) > 500:
            skipped += 1; continue
        with torch.no_grad():
            out = model(ps, packs[v][len(ps) - 1], 1.0, return_output=True)
        w, dur = out.audio.float().cpu().numpy(), out.pred_dur.tolist()
        if len(dur) != len(ps) + 2 or len(w) != 600 * sum(dur):
            skipped += 1; continue
        path = os.path.abspath(os.path.join(OUT, v, f"more_{n[v]:06d}.wav")); n[v] += 1
        os.makedirs(os.path.dirname(path), exist_ok=True)
        sf.write(path, w, 24000)
        f.write(json.dumps({"path": path, "text": t, "phonemes": ps, "dur": dur, "speaker": v,
                            "spk": VOICES.index(v), "duration": round(len(w) / 24000, 3)}, ensure_ascii=False) + "\n")
        said[v].add(t); hours[v] += len(w) / 24000 / 3600
        if sum(n.values()) % 500 == 0:
            f.flush(); print({x: round(h, 2) for x, h in hours.items()}, "skipped", skipped, flush=True)
print("DONE", {v: round(h, 2) for v, h in hours.items()}, "skipped", skipped, flush=True)
