"""Bhole-STT: log-mel -> 4x conv subsampling -> Bhole blocks -> CTC over characters."""
import torch
import torch.nn as nn

from .audio import STT_SR, STTMel, load
from .block import BholeStack
from .text import BLANK, VOCAB, decode


class BholeSTT(nn.Module):
    def __init__(self, d=176, n=16, heads=4, window=32, dropout=0.1, n_mels=80, loops=1):
        super().__init__()
        self.config = dict(d=d, n=n, heads=heads, window=window, dropout=dropout, n_mels=n_mels)
        if loops != 1:  # only stored when used, so configs of existing models stay unchanged
            self.config["loops"] = loops
        self.sub = nn.Sequential(
            nn.Conv1d(n_mels, d, 3, stride=2), nn.SiLU(),
            nn.Conv1d(d, d, 3, stride=2), nn.SiLU())
        self.blocks = BholeStack(n, d, loops=loops, heads=heads, window=window, dropout=dropout)
        self.head = nn.Linear(d, len(VOCAB))

    @staticmethod
    def out_lens(lens):
        return (((lens - 3) // 2 + 1) - 3) // 2 + 1

    def forward(self, feat, lens):
        """feat (B, 80, T), lens (B,) -> logits (B, T', 29), out lens (B,)."""
        x = self.sub(feat).transpose(1, 2)
        ol = self.out_lens(lens).clamp(min=1, max=x.shape[1])
        mask = torch.arange(x.shape[1], device=x.device)[None] < ol[:, None]
        return self.head(self.blocks(x, mask)), ol


# ------------------------------------------------------------ decoding + metrics
def greedy(logits, lens) -> list[str]:
    ids = logits.argmax(-1).cpu()
    out = []
    for b in range(ids.shape[0]):
        prev, keep = -1, []
        for i in ids[b, : int(lens[b])].tolist():
            if i != prev and i != BLANK:
                keep.append(i)
            prev = i
        out.append(" ".join(decode(keep).split()))
    return out


def _edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def wer(refs, hyps) -> float:
    return sum(_edits(r.split(), h.split()) for r, h in zip(refs, hyps)) / max(1, sum(len(r.split()) for r in refs))


def cer(refs, hyps) -> float:
    return sum(_edits(r, h) for r, h in zip(refs, hyps)) / max(1, sum(len(r) for r in refs))


# ------------------------------------------------------------ export / inference
def save_inference(model: BholeSTT, path, state_dict=None, charlm=None) -> None:
    """charlm: a nlm.save(...) blob - the built-in language model, kept in the same file."""
    sd = state_dict if state_dict is not None else model.state_dict()
    blob = {"kind": "bhole-stt", "config": model.config, "vocab": VOCAB,
            "model": {k: v.half() if v.is_floating_point() else v for k, v in sd.items()}}
    if charlm is not None:
        blob["charlm"] = charlm
    torch.save(blob, path)


def load_decoder(path, beam=16):
    """The beam-search decoder with the file's built-in language model, or None if it has none."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if "charlm" not in ck:
        return None
    from .lm import BeamDecoder
    from .nlm import load
    return BeamDecoder(clm=load(ck["charlm"]), beam=beam)


def load_stt(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = BholeSTT(**ck["config"])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["model"].items()})
    return model.eval().to(device), STTMel(ck["config"]["n_mels"]).to(device)


@torch.no_grad()
def transcribe(model, frontend, wav, device="cpu", chunk_s=30, decoder=None) -> str:
    """wav: 1-D 16 kHz tensor or a file path. Long audio is cut into chunk_s pieces.
    decoder: optional bhole.lm.BeamDecoder (beam search + word LM); greedy when None."""
    if isinstance(wav, str):
        wav = load(wav, STT_SR)
    step, texts = int(chunk_s * STT_SR), []
    for s in range(0, wav.numel(), step):
        chunk = wav[s: s + step]
        if chunk.numel() < STT_SR // 10:  # < 0.1 s: nothing to recognise
            continue
        feat, fl = frontend(chunk[None].to(device), torch.tensor([chunk.numel()], device=device))
        logits, ol = model(feat, fl)
        if decoder is None:
            texts.append(greedy(logits.float(), ol)[0])
        else:
            texts.append(decoder.decode(logits[0, : int(ol[0])].float().log_softmax(-1).cpu().numpy()))
    return " ".join(t for t in texts if t)


@torch.no_grad()
def collect_log_probs(model, frontend, rows, device="cpu", batch_seconds=300, max_items=64, num_workers=2,
                      amp_dtype=None):
    """Per-utterance [T, V] float32 log-probs (numpy) in the order of `rows` - run the network once,
    then try many decoder settings on CPU."""
    from torch.utils.data import DataLoader

    from .data import STTDataset, bucket_batches, stt_collate

    model.eval()
    batches = bucket_batches([r["duration"] for r in rows], batch_seconds, max_items, shuffle=False)
    dl = DataLoader(STTDataset(rows), batch_sampler=batches, collate_fn=stt_collate, num_workers=num_workers)
    out, order = [None] * len(rows), [i for b in batches for i in b]
    k = 0
    for wav, wl, _, _ in dl:
        feat, fl = frontend(wav.to(device), wl.to(device))
        with torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu",
                            dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            logits, ol = model(feat, fl)
        lp = logits.float().log_softmax(-1).cpu().numpy()
        for b in range(lp.shape[0]):
            out[order[k]] = lp[b, : int(ol[b])].copy()
            k += 1
    return out


@torch.no_grad()
def evaluate(model, frontend, rows, device="cpu", batch_seconds=300, max_items=64, num_workers=2,
             amp_dtype=None) -> dict:
    """Greedy WER/CER over manifest rows {"path", "text", "duration"}."""
    from torch.utils.data import DataLoader

    from .data import STTDataset, bucket_batches, stt_collate

    was = model.training
    model.eval()
    batches = bucket_batches([r["duration"] for r in rows], batch_seconds, max_items, shuffle=False)
    dl = DataLoader(STTDataset(rows), batch_sampler=batches, collate_fn=stt_collate, num_workers=num_workers)
    refs, hyps, order = [], [], [i for b in batches for i in b]
    for wav, wl, tgt, tl in dl:
        feat, fl = frontend(wav.to(device), wl.to(device))
        with torch.autocast(device_type="cuda" if str(device).startswith("cuda") else "cpu",
                            dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            logits, ol = model(feat, fl)
        hyps += greedy(logits.float(), ol)
        off = 0
        for L in tl.tolist():
            refs.append(decode(tgt[off: off + L].tolist()))
            off += L
    model.train(was)
    return {"wer": wer(refs, hyps), "cer": cer(refs, hyps), "n": len(refs),
            "pairs": [(rows[i]["path"], r, h) for i, r, h in zip(order, refs, hyps)]}
