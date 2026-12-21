"""Word 3-gram language model + CTC prefix beam search for Bhole-STT, written from scratch (numpy only).

The acoustic model only knows letters, so it makes spelling-level mistakes ("there" / "their", "cad" / "cat").
The beam search keeps the `beam` most likely letter sequences and re-ranks them with a word language model:

    score = log P_acoustic(text) + alpha * log P_lm(words) + beta * n_words

LM: interpolated Kneser-Ney 3-gram (Chen & Goodman), counted with numpy over integer-packed n-grams,
pruned by count, stored as sorted int64 keys + float16 log-probs (`.npz`).
"""
import bisect
import gzip
import json
import math
from array import array
from collections import Counter

import numpy as np

from .text import BLANK, VOCAB

BOS, EOS, UNK = "<s>", "</s>", "<unk>"
_B = 21                      # bits per word id (vocab < 2M words)
_M = (1 << _B) - 1
NEG = -1e30


def _discount(counts) -> float:
    n1, n2 = int((counts == 1).sum()), int((counts == 2).sum())
    return min(0.9, max(0.1, n1 / (n1 + 2 * n2))) if n1 + n2 else 0.5


class WordLM:
    def __init__(self, vocab, uni_lp, bi_keys, bi_lp, bi_bow, tri_keys, tri_lp, ctx_keys, ctx_bow, params=None):
        self.vocab = list(vocab)
        self.word2id = {w: i for i, w in enumerate(self.vocab)}
        self.bos, self.eos, self.unk = self.word2id[BOS], self.word2id[EOS], self.word2id[UNK]
        self.uni_lp, self.bi_bow = np.asarray(uni_lp, np.float32), np.asarray(bi_bow, np.float32)
        self.bi_keys, self.bi_lp = np.asarray(bi_keys, np.int64), np.asarray(bi_lp, np.float32)
        self.tri_keys, self.tri_lp = np.asarray(tri_keys, np.int64), np.asarray(tri_lp, np.float32)
        self.ctx_keys, self.ctx_bow = np.asarray(ctx_keys, np.int64), np.asarray(ctx_bow, np.float32)
        self.params = dict(params or {"alpha": 0.5, "beta": 1.0})
        self._words_sorted = sorted(w for w in self.vocab if w not in (BOS, EOS, UNK))
        self._cache, self._prefix = {}, {}

    # ------------------------------------------------------------------ queries
    @staticmethod
    def _find(keys, k):
        i = int(np.searchsorted(keys, k))
        return i if i < len(keys) and keys[i] == k else -1

    def _p2(self, b, w):
        i = self._find(self.bi_keys, (b << _B) | w)
        return float(self.bi_lp[i]) if i >= 0 else float(self.bi_bow[b] + self.uni_lp[w])

    def score(self, hist, w) -> float:
        """Natural-log P(w | hist); hist is a tuple of up to two previous word ids."""
        key = (hist[-2:], w)
        s = self._cache.get(key)
        if s is not None:
            return s
        if len(hist) >= 2:
            a, b = hist[-2], hist[-1]
            i = self._find(self.tri_keys, (a << 2 * _B) | (b << _B) | w)
            if i >= 0:
                s = float(self.tri_lp[i])
            else:
                j = self._find(self.ctx_keys, (a << _B) | b)
                s = (float(self.ctx_bow[j]) if j >= 0 else 0.0) + self._p2(b, w)
        elif len(hist) == 1:
            s = self._p2(hist[0], w)
        else:
            s = float(self.uni_lp[w])
        if len(self._cache) > 500_000:
            self._cache.clear()
        self._cache[key] = s
        return s

    def is_prefix(self, p) -> bool:
        r = self._prefix.get(p)
        if r is None:
            i = bisect.bisect_left(self._words_sorted, p)
            r = i < len(self._words_sorted) and self._words_sorted[i].startswith(p)
            if len(self._prefix) > 200_000:
                self._prefix.clear()
            self._prefix[p] = r
        return r

    # ------------------------------------------------------------------ io
    def save(self, path):
        np.savez_compressed(
            path, vocab=np.frombuffer("\n".join(self.vocab).encode("utf-8"), np.uint8),
            uni_lp=self.uni_lp.astype(np.float16), bi_keys=self.bi_keys, bi_lp=self.bi_lp.astype(np.float16),
            bi_bow=self.bi_bow.astype(np.float16), tri_keys=self.tri_keys, tri_lp=self.tri_lp.astype(np.float16),
            ctx_keys=self.ctx_keys, ctx_bow=self.ctx_bow.astype(np.float16),
            params=np.frombuffer(json.dumps(self.params).encode(), np.uint8))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        vocab = z["vocab"].tobytes().decode("utf-8").split("\n")
        params = json.loads(z["params"].tobytes().decode()) if "params" in z else None
        return cls(vocab, z["uni_lp"], z["bi_keys"], z["bi_lp"], z["bi_bow"], z["tri_keys"], z["tri_lp"],
                   z["ctx_keys"], z["ctx_bow"], params)

    def size_info(self) -> dict:
        return {"words": len(self.vocab), "bigrams": len(self.bi_keys), "trigrams": len(self.tri_keys),
                "contexts": len(self.ctx_keys)}


def build_lm(lines, vocab_size=200_000, min_count2=2, min_count3=2, uniform=1e-3, log=None) -> WordLM:
    """lines: a re-iterable of normalized sentences (lowercase words separated by spaces)."""
    say = log or (lambda *_: None)
    counts = Counter()
    for line in lines:
        counts.update(line.split())
    words = [w for w, _ in counts.most_common(vocab_size)]
    vocab = [BOS, EOS, UNK] + words
    w2i = {w: i for i, w in enumerate(vocab)}
    V, bos, eos, unk = len(vocab), 0, 1, 2
    seq = array("q")
    for line in lines:
        ws = line.split()
        if ws:
            seq.append(bos)
            seq.extend(w2i.get(w, unk) for w in ws)
            seq.append(eos)
    s = np.frombuffer(seq, dtype=np.int64)
    say(f"{len(s):,} tokens, vocab {V:,} (covers {sum(counts[w] for w in words) / max(1, sum(counts.values())):.2%} of words)")

    # bigrams (a, b) inside a sentence; trigrams (a, b, c) inside a sentence
    a2, b2 = s[:-1], s[1:]
    u2, c2 = np.unique(((a2 << _B) | b2)[a2 != eos], return_counts=True)
    a3, b3, c3_ = s[:-2], s[1:-1], s[2:]
    v3 = (a3 != eos) & (b3 != eos)
    u3, c3 = np.unique(((a3 << 2 * _B) | (b3 << _B) | c3_)[v3], return_counts=True)
    del a2, b2, a3, b3, c3_, v3

    # unigram: KN continuation counts N1+(. w), interpolated with a uniform floor
    cont1 = np.bincount(u2 & _M, minlength=V).astype(np.float64)
    p1 = (1 - uniform) * cont1 / cont1.sum() + uniform / (V - 1)
    p1[bos] = 0.0

    # bigram: KN counts = number of distinct left words (raw counts after <s>)
    ubc, ncont = np.unique(u3 & ((1 << 2 * _B) - 1), return_counts=True)
    bctx = u2 >> _B
    k2 = c2.astype(np.float64)
    nb = bctx != bos
    k2[nb] = ncont[np.searchsorted(ubc, u2[nb])]
    D2 = _discount(k2)
    Kb = np.bincount(bctx, weights=k2, minlength=V)
    Nb = np.bincount(bctx, minlength=V).astype(np.float64)
    gam2 = np.where(Kb > 0, D2 * Nb / np.maximum(Kb, 1e-12), 1.0)
    p2 = np.maximum(k2 - D2, 0) / Kb[bctx] + gam2[bctx] * p1[u2 & _M]

    # trigram: raw counts
    ctx, inv = np.unique(u3 >> _B, return_inverse=True)
    D3 = _discount(c3)
    C = np.bincount(inv, weights=c3).astype(np.float64)
    N = np.bincount(inv).astype(np.float64)
    gam3 = D3 * N / C
    p2_of = p2[np.searchsorted(u2, u3 & ((1 << 2 * _B) - 1))]
    p3 = np.maximum(c3 - D3, 0) / C[inv] + gam3[inv] * p2_of

    keep2, keep3, keepc = c2 >= min_count2, c3 >= min_count3, C >= min_count3
    with np.errstate(divide="ignore"):
        lm = WordLM(vocab, np.log(p1), u2[keep2], np.log(p2[keep2]), np.log(gam2),
                    u3[keep3], np.log(p3[keep3]), ctx[keepc], np.log(gam3[keepc]))
    say(f"discounts D2={D2:.2f} D3={D3:.2f}; kept {lm.size_info()}")
    return lm


def read_corpus(gz_path, every=1, max_lines=None):
    """Lines of the LibriSpeech LM corpus (uppercase, one sentence per line) -> lowercase list."""
    out = []
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % every == 0:
                out.append(line.strip().lower())
                if max_lines and len(out) >= max_lines:
                    break
    return out


# ---------------------------------------------------------------------- decoder
def _lse(a, b):
    if a < b:
        a, b = b, a
    return a if b <= NEG else a + math.log1p(math.exp(b - a))


class BeamDecoder:
    """CTC prefix beam search over Bhole-STT's characters, with optional word LM shallow fusion."""

    def __init__(self, lm=None, alpha=None, beta=None, beam=16, prune=-8.0, unk_penalty=-10.0, max_cands=8,
                 clm=None, gamma=None):
        """lm: word n-gram (WordLM); clm: built-in character LM (nlm.CharLM), weight gamma. Either, both or none."""
        self.lm, self.beam, self.prune, self.unk_penalty, self.max_cands = lm, beam, prune, unk_penalty, max_cands
        self.clm = clm
        p = dict(getattr(clm, "params", {}) or {}, **(lm.params if lm is not None else {}))
        self.alpha = p.get("alpha", 0.5) if alpha is None else alpha
        self.beta = p.get("beta", 1.0) if beta is None else beta
        self.gamma = (p.get("gamma", 0.5) if gamma is None else gamma) if clm is not None else 0.0
        if lm is None:
            self.alpha = 0.0
            if clm is None:
                self.beta = 0.0

    def _extend(self, parent, ch):
        lm_total, nw, hist, partial, ok = parent
        if ch == " ":                                    # a word is complete
            if self.lm is None:
                return (0.0, nw + 1, hist, "", True)
            wid = self.lm.word2id.get(partial, self.lm.unk)
            s = self.lm.score(hist, wid) + (self.unk_penalty if wid == self.lm.unk else 0.0)
            return (lm_total + s, nw + 1, (hist[-1], wid), "", True)
        partial = partial + ch
        return (lm_total, nw, hist, partial, self.lm.is_prefix(partial) if self.lm is not None else True)

    def _rank(self, pb, pnb, inf):
        lm_total, nw, _, _, ok = inf
        return _lse(pb, pnb) + self.alpha * (lm_total + (0.0 if ok else self.unk_penalty)) + self.beta * nw

    def decode(self, log_probs) -> str:
        """log_probs: [T, V] numpy array of per-frame log-softmax outputs."""
        lp = np.asarray(log_probs, dtype=np.float32)
        start_hist = (self.lm.bos,) if self.lm is not None else ()
        info = {"": (0.0, 0, start_hist, "", True)}
        beams = {"": (0.0, NEG)}
        cs, cscore, g = None, {"": 0.0}, self.gamma
        if self.clm is not None:
            from .nlm import CharScorer
            cs = CharScorer(self.clm)
        for row in lp:
            if cs is not None:
                cs.ensure(beams.keys())
            cands = np.nonzero(row > self.prune)[0]
            cands = cands[cands != BLANK]
            if len(cands) > self.max_cands:
                cands = cands[np.argsort(-row[cands])[: self.max_cands]]
            r = row.tolist()
            blank = r[BLANK]
            nxt = {}
            for text, (pb, pnb) in beams.items():
                tot = _lse(pb, pnb)
                e = nxt.get(text)
                if e is None:
                    e = nxt[text] = [NEG, NEG]
                e[0] = _lse(e[0], tot + blank)
                last = text[-1] if text else ""
                for c in cands.tolist():
                    ch, l = VOCAB[c], r[c]
                    if ch == last:
                        e[1] = _lse(e[1], pnb + l)     # repeated char collapses
                        p_new = pb + l                 # a new char needs a blank in between
                    else:
                        p_new = tot + l
                    if p_new <= NEG / 2:
                        continue
                    if ch == " " and (not text or last == " "):   # leading / double space: no new text
                        if text:
                            e[1] = _lse(e[1], p_new)
                        else:
                            e[0] = _lse(e[0], p_new)
                        continue
                    child = text + ch
                    if child not in info:
                        info[child] = self._extend(info[text], ch)
                        if cs is not None:
                            cscore[child] = cscore[text] + cs.logp(text, c)
                    f = nxt.get(child)
                    if f is None:
                        f = nxt[child] = [NEG, NEG]
                    f[1] = _lse(f[1], p_new)
            ranked = sorted(nxt.items(), key=lambda kv: self._rank(kv[1][0], kv[1][1], info[kv[0]])
                            + g * cscore.get(kv[0], 0.0), reverse=True)
            beams = {k: (v[0], v[1]) for k, v in ranked[: self.beam]}

        best, best_s = "", -math.inf
        for text, (pb, pnb) in beams.items():
            inf = info[text]
            if inf[3]:                                      # finish the last word
                inf = self._extend(inf, " ")
            lm_total = inf[0]
            if self.lm is not None:
                lm_total += self.lm.score(inf[2], self.lm.eos)
            s = _lse(pb, pnb) + self.alpha * lm_total + self.beta * inf[1]
            if cs is not None:
                cs.ensure([text])
                s += g * (cscore[text] + cs.logp(text, 0))  # + end of sentence
            if s > best_s:
                best, best_s = text, s
        return " ".join(best.split())


# ---------------------------------------------------------------------- parallel decoding / tuning
_G = {}


def _job(args):
    lp, alpha, beta, beam = args[:4]
    gamma = args[4] if len(args) > 4 else None
    return BeamDecoder(_G.get("lm"), alpha, beta, beam, clm=_G.get("clm"), gamma=gamma).decode(lp)


def decode_many(log_probs, lm, alpha=None, beta=None, beam=16, workers=8):
    """Decode a list of [T, V] arrays; uses forked worker processes where available (Linux)."""
    import multiprocessing as mp
    a = alpha if alpha is not None else (lm.params["alpha"] if lm is not None else 0.0)
    b = beta if beta is not None else (lm.params["beta"] if lm is not None else 0.0)
    _G["lm"] = lm
    jobs = [(x, a, b, beam) for x in log_probs]
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:   # children share the LM copy-on-write
            return pool.map(_job, jobs, chunksize=8)
    return [_job(j) for j in jobs]
