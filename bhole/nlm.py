"""Built-in language model for Bhole-STT: a small character GRU stored inside the STT file.

The acoustic model hears letters; this model knows which letter sequences are English. During CTC prefix
beam search every new character of a hypothesis is scored with it (shallow fusion):

    score = log P_acoustic(text) + gamma * log P_charlm(text) + beta * n_words

Characters are Bhole's 29-symbol alphabet; id 0 (the CTC blank) doubles as the sentence boundary.
"""
import math
import random

import torch
import torch.nn as nn

from .text import CHAR2ID, VOCAB

BOUND = 0


class CharLM(nn.Module):
    def __init__(self, d=320, layers=2, emb=64):
        super().__init__()
        self.config = dict(d=d, layers=layers, emb=emb)
        self.emb = nn.Embedding(len(VOCAB), emb)
        self.rnn = nn.GRU(emb, d, layers, batch_first=True)
        self.out = nn.Linear(d, len(VOCAB))

    def forward(self, x, h=None):
        """x (B, L) char ids -> logits (B, L, V) for the next char, final state."""
        y, h = self.rnn(self.emb(x), h)
        return self.out(y), h


def encode_line(text: str) -> list[int]:
    return [CHAR2ID[c] for c in " ".join(text.split()) if c in CHAR2ID and c != "<blank>"]


def stream_batches(lines, batch, length, seed=0):
    """Endless (B, length + 1) chunks of the shuffled corpus joined by boundary symbols."""
    rng = random.Random(seed)
    while True:
        rng.shuffle(lines)
        buf = []
        for ln in lines:
            buf += [BOUND] + encode_line(ln)
            while len(buf) >= batch * (length + 1):
                x = torch.tensor(buf[: batch * (length + 1)]).view(batch, length + 1)
                buf = buf[batch * (length + 1):]
                yield x


def train_charlm(lines, steps=30000, batch=128, length=256, lr=2e-3, device="cuda", log=print, **model_kw):
    from .trainutil import cosine_lr
    model = CharLM(**model_kw).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, 500, steps))
    tot = 0.0
    for step, x in enumerate(stream_batches(lines, batch, length), 1):
        x = x.to(device)
        logits, _ = model(x[:, :-1])
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        tot += loss.item()
        if step % 500 == 0:
            log(f"charlm step {step} | bits/char {tot / 500 / math.log(2):.3f}")
            tot = 0.0
        if step >= steps:
            break
    return model.cpu().eval()


@torch.no_grad()
def bits_per_char(model, lines, device="cpu") -> float:
    model = model.to(device).eval()
    tot, n = 0.0, 0
    for ln in lines:
        ids = [BOUND] + encode_line(ln) + [BOUND]
        x = torch.tensor([ids], device=device)
        logits, _ = model(x[:, :-1])
        tot += nn.functional.cross_entropy(logits[0], x[0, 1:], reduction="sum").item(); n += len(ids) - 1
    return tot / max(1, n) / math.log(2)


class CharScorer:
    """Incremental scoring for beam search: prefix text -> (GRU state, log P(next char)). Cached; new prefixes
    are always one character longer than a cached one, so each needs a single (batched) GRU step."""

    def __init__(self, model: CharLM):
        self.m = model.eval()
        x = torch.tensor([[BOUND]])
        with torch.no_grad():
            logits, h = self.m(x)
        self.cache = {"": (h[:, 0], logits[0, -1].log_softmax(-1).tolist())}

    @torch.no_grad()
    def ensure(self, prefixes):
        todo = set()
        for p in prefixes:  # also any uncached ancestors (rare)
            while p not in self.cache and p not in todo:
                todo.add(p); p = p[:-1]
        while todo:
            ready = [p for p in todo if p[:-1] in self.cache]
            h = torch.stack([self.cache[p[:-1]][0] for p in ready], 1).contiguous()
            x = torch.tensor([[CHAR2ID[p[-1]]] for p in ready])
            logits, h2 = self.m(x, h)
            lp = logits[:, -1].log_softmax(-1).tolist()
            for i, p in enumerate(ready):
                self.cache[p] = (h2[:, i], lp[i])
            todo.difference_update(ready)

    def logp(self, prefix, ch_id) -> float:
        return self.cache[prefix][1][ch_id]


def save(model: CharLM, params=None) -> dict:
    return {"config": model.config, "params": params or {},
            "model": {k: v.half() for k, v in model.state_dict().items()}}


def load(blob) -> CharLM:
    m = CharLM(**blob["config"])
    m.load_state_dict({k: v.float() for k, v in blob["model"].items()})
    m.params = blob.get("params", {})
    return m.eval()
