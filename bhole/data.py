"""Manifests, datasets and length-bucketed batching for all three trainers."""
import json
import random

import torch
import torchaudio
from torch.utils.data import Dataset

from .audio import STT_SR, TTS_SR, load
from .text import encode


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def bucket_batches(durations, max_seconds, max_items, seed=0, shuffle=True) -> list[list[int]]:
    """Group similar lengths so padding is small. A batch holds <= max_seconds of padded audio
    (longest item x batch size) and <= max_items items; one over-long item gets its own batch."""
    rng = random.Random(seed)
    key = (lambda i: durations[i] * (1 + 0.1 * rng.random())) if shuffle else (lambda i: durations[i])
    batches, cur, cur_max = [], [], 0.0
    for i in sorted(range(len(durations)), key=key):
        m = max(cur_max, durations[i])
        if cur and (m * (len(cur) + 1) > max_seconds or len(cur) >= max_items):
            batches.append(cur)
            cur, m = [], durations[i]
        cur.append(i)
        cur_max = m
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


class STTDataset(Dataset):
    """rows: {"path", "text", "duration"} -> (wave at 16 kHz, character ids)."""

    def __init__(self, rows, speed_perturb=False):
        self.rows, self.speed_perturb = rows, speed_perturb

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        wav = load(r["path"], STT_SR)
        if self.speed_perturb:
            f = random.choice((0.9, 1.0, 1.1))
            if f != 1.0:  # play faster/slower: resample as if recorded at f * 16 kHz
                wav = torchaudio.functional.resample(wav, int(STT_SR * f), STT_SR)
        return wav, torch.tensor(encode(r["text"]), dtype=torch.long)


def stt_collate(batch):
    wavs, ids = zip(*batch)
    wav_lens = torch.tensor([w.numel() for w in wavs])
    W = torch.zeros(len(wavs), int(wav_lens.max()))
    for i, w in enumerate(wavs):
        W[i, : w.numel()] = w
    return W, wav_lens, torch.cat(ids), torch.tensor([len(x) for x in ids])


class TTSDataset(Dataset):
    """rows: {"feat": path to .pt with mel[T,100], pitch[N], dur[N], ids[N], spk}."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        d = torch.load(self.rows[i]["feat"], map_location="cpu", weights_only=True)
        if "spk" in self.rows[i]:  # the manifest's speaker id wins (lets a subset renumber its speakers)
            d["spk"] = type(d["spk"])(self.rows[i]["spk"]) if not torch.is_tensor(d["spk"]) else torch.tensor(self.rows[i]["spk"], dtype=d["spk"].dtype)
        return d


def _pad(seqs, value=0):
    out = torch.full((len(seqs), max(s.shape[0] for s in seqs), *seqs[0].shape[1:]), value, dtype=seqs[0].dtype)
    for i, s in enumerate(seqs):
        out[i, : s.shape[0]] = s
    return out


def tts_collate(batch):
    return {
        "ids": _pad([b["ids"] for b in batch]),
        "ids_lens": torch.tensor([b["ids"].numel() for b in batch]),
        "dur": _pad([b["dur"] for b in batch]),
        "pitch": _pad([b["pitch"].float() for b in batch]),
        "mel": _pad([b["mel"].float() for b in batch]),
        "mel_lens": torch.tensor([b["mel"].shape[0] for b in batch]),
        "spk": torch.tensor([int(b["spk"]) for b in batch]),
    }


class VocDataset(Dataset):
    """rows: {"path"} -> random 24 kHz segment of `segment` samples (zero-padded if short).
    Mel is computed from the segment on the GPU inside the trainer."""

    def __init__(self, rows, segment=8192):
        self.rows, self.segment = rows, segment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        wav = load(self.rows[i]["path"], TTS_SR)
        if "gta" in self.rows[i]:
            return self._gta(i, wav)
        if wav.numel() <= self.segment:
            return torch.nn.functional.pad(wav, (0, self.segment - wav.numel()))
        s = random.randint(0, wav.numel() - self.segment)
        return wav[s: s + self.segment]

    def _gta(self, i, wav):
        """-> (wave segment, mel input of segment//hop + 1 frames): the acoustic model's teacher-forced mel
        (rows with "gta") with probability 1 - real_mel_p, else the mel of the real segment."""
        from .audio import TTS_HOP, TTSMel
        if not hasattr(self, "_mel"):
            self._mel = TTSMel()
        hop, n = TTS_HOP, self.segment // TTS_HOP
        gta = torch.load(self.rows[i]["gta"], map_location="cpu", weights_only=True).float()
        T = min(gta.shape[0], wav.numel() // hop + 1)
        f = random.randint(0, max(0, T - n - 1))
        y = wav[f * hop: f * hop + self.segment]
        y = torch.nn.functional.pad(y, (0, self.segment - y.numel()))
        if random.random() < getattr(self, "real_mel_p", 0.3):
            with torch.no_grad():
                m = self._mel(y[None])[0].T
        else:
            m = gta[f: f + n + 1]
            if m.shape[0] < n + 1:  # pad with the log-mel floor (silence)
                m = torch.cat([m, m.new_full((n + 1 - m.shape[0], m.shape[1]), m.min().item())])
        return y, m
