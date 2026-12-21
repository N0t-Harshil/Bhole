"""Regenerate the Kokoro teacher data from OUR phonemizer's output, keeping Kokoro's exact per-phoneme durations.
    python recipes/kokoro_regen.py [--device cuda] [--limit N]
Reads the texts/voices of features_kokoro/{e2e_train,dev}.jsonl, writes data/kokoro_ph/<voice>/<n>.wav and
data/kokoro_ph/{train,dev}.jsonl rows {path, text, phonemes, dur (Kokoro 600-sample units, incl. <bos>/<eos>), speaker,
spk, duration}. Resumable. All Kokoro files stay inside the project."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
os.environ.update(HF_HOME=os.path.join(ROOT, "runs", "hf_cache"), HF_HUB_OFFLINE="1")
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "runs", "kokoro_pkgs"))
import soundfile as sf, torch
from kokoro import KModel
from bhole.g2p import build_g2p

p = argparse.ArgumentParser()
p.add_argument("--device", default="cuda"); p.add_argument("--limit", type=int, default=0)
a = p.parse_args()
M = os.path.join(ROOT, "runs", "kokoro_model")
model = KModel(repo_id="hexgrad/Kokoro-82M", config=os.path.join(M, "config.json"),
               model=os.path.join(M, "kokoro-v1_0.pth")).to(a.device).eval()
g2p = build_g2p(torch.load("runs/g2p/g2p.pt", weights_only=False), a.device)
voices = {}
OUT = os.path.join("data", "kokoro_ph")
for split, src in (("dev", "features_kokoro/dev.jsonl"), ("train", "features_kokoro/e2e_train.jsonl")):
    rows = [json.loads(l) for l in open(src, encoding="utf-8")]
    rows = rows[: a.limit] if a.limit else rows
    man = os.path.join(OUT, f"{split}.jsonl")
    os.makedirs(OUT, exist_ok=True)
    done = {json.loads(l)["path"] for l in open(man, encoding="utf-8")} if os.path.exists(man) else set()
    skipped = 0
    with open(man, "a", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            v = r["speaker"]
            path = os.path.abspath(os.path.join(OUT, v, f"{split}_{i:06d}.wav"))
            if path in done:
                continue
            ps = g2p.phonemize(r["text"])
            if not ps or len(ps) > 500:
                skipped += 1; continue
            if v not in voices:
                voices[v] = torch.load(os.path.join(M, "voices", f"{v}.pt"), weights_only=True).to(a.device)
            with torch.no_grad():
                out = model(ps, voices[v][len(ps) - 1], 1.0, return_output=True)
            w, dur = out.audio.float().cpu().numpy(), out.pred_dur.tolist()
            if len(dur) != len(ps) + 2 or len(w) != 600 * sum(dur):
                skipped += 1; continue
            os.makedirs(os.path.dirname(path), exist_ok=True)
            sf.write(path, w, 24000)
            f.write(json.dumps({"path": path, "text": r["text"], "phonemes": ps, "dur": dur, "speaker": v,
                                "spk": r["spk"], "duration": round(len(w) / 24000, 3)}, ensure_ascii=False) + "\n")
            if i % 500 == 0:
                f.flush(); print(f"{split} {i}/{len(rows)} skipped {skipped}", flush=True)
    print(f"{split} done, skipped {skipped}", flush=True)
