"""Turn TTS audio + text into training features, using our own STT as the aligner.

    python -m bhole.prepare_tts --config prep.json
Config: stt (bhole_stt.pt), manifest (rows {path, text, speaker}), out_dir, min_score (mean log-prob
per STT frame below which an utterance is dropped), num_workers, device, start/end (optional slice
for running several shards in parallel).

Per utterance: 24 kHz mel + per-frame pitch (in data workers) -> STT CTC log-probs -> Viterbi
alignment of " text " -> spike-to-spike durations in mel frames -> per-character mean pitch.
Writes out_dir/feats/<n>.pt, out_dir/features.jsonl and out_dir/speakers.json.
"""
import json
import os
from collections import Counter

import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

from .align import durations, viterbi
from .audio import STT_SR, TTS_SR, TTSMel, load, pitch
from .data import read_jsonl, write_jsonl
from .stt import load_stt
from .trainutil import load_config
from .tts import text_to_ids

DEFAULTS = {"min_score": -2.0, "num_workers": 8, "device": None, "start": 0, "end": None}


class _Feats(Dataset):
    def __init__(self, rows):
        self.rows, self.mel = rows, TTSMel()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        wav = load(self.rows[i]["path"], TTS_SR)
        return i, wav, self.mel(wav[None])[0].T.contiguous(), pitch(wav)


def main(cfg=None):
    cfg = load_config(cfg, DEFAULTS)
    device = cfg["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
    rows = read_jsonl(cfg["manifest"])
    names = sorted({r["speaker"] for r in rows})
    spk_index = {s: i for i, s in enumerate(names)}
    rows = rows[cfg["start"]: cfg["end"]]
    feat_dir = os.path.join(cfg["out_dir"], "feats")
    os.makedirs(feat_dir, exist_ok=True)
    model, fe = load_stt(cfg["stt"], device)

    out, reasons, minutes = [], Counter(), Counter()
    dl = DataLoader(_Feats(rows), batch_size=None, num_workers=cfg["num_workers"])
    with torch.no_grad():
        for n, (i, wav, mel, f0) in enumerate(dl):
            r = rows[i]
            try:
                ids = text_to_ids(r["text"])
            except ValueError:
                reasons["empty_text"] += 1
                continue
            w16 = torchaudio.functional.resample(wav.to(device), TTS_SR, STT_SR)
            feat, fl = fe(w16[None], torch.tensor([w16.numel()], device=device))
            logits, ol = model(feat, fl)
            lp = logits[0, : int(ol[0])].float().log_softmax(-1)
            try:
                firsts, score = viterbi(lp, ids)
                dur = durations(firsts, lp.shape[0], mel.shape[0], mel.shape[0] / lp.shape[0])
            except ValueError:
                reasons["too_fast"] += 1
                continue
            score /= lp.shape[0]
            if score < cfg["min_score"]:
                reasons["low_score"] += 1
                continue
            # mean log-F0 of voiced frames inside each character's span (0 = unvoiced)
            bounds = torch.tensor([0] + dur).cumsum(0)
            f0 = f0[: mel.shape[0]]
            cp = []
            for a, b in zip(bounds[:-1].tolist(), bounds[1:].tolist()):
                seg = f0[a:b]
                v = seg[seg > 0]
                cp.append(float(v.mean()) if v.numel() else 0.0)
            path = os.path.join(feat_dir, f"{cfg['start'] + int(i):08d}.pt")
            torch.save({"mel": mel.half(), "pitch": torch.tensor(cp), "dur": torch.tensor(dur),
                        "ids": torch.tensor(ids), "spk": spk_index[r["speaker"]]}, path)
            out.append({"feat": path, "frames": int(mel.shape[0]), "speaker": r["speaker"],
                        "spk": spk_index[r["speaker"]], "text": r["text"], "score": round(score, 4)})
            minutes[r["speaker"]] += wav.numel() / TTS_SR / 60
            if (n + 1) % 2000 == 0:
                print(f"{n + 1}/{len(rows)} done, kept {len(out)}, dropped {dict(reasons)}", flush=True)

    suffix = "" if cfg["start"] == 0 and cfg["end"] is None else f".{cfg['start']}"
    write_jsonl(os.path.join(cfg["out_dir"], f"features{suffix}.jsonl"), out)
    # parallel shards all write this file: write a private temp file, then atomically replace
    spk_path = os.path.join(cfg["out_dir"], "speakers.json")
    tmp = f"{spk_path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump([{"id": spk_index[s], "name": s, "minutes": round(minutes.get(s, 0.0), 1)} for s in names], f, indent=1)
    os.replace(tmp, spk_path)
    summary = {"kept": len(out), "dropped": sum(reasons.values()), "reasons": dict(reasons)}
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    main()
