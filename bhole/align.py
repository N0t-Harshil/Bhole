"""CTC forced alignment, written by hand: which STT frame does each character start on?

The CTC path runs over the 'extended' sequence  _ c1 _ c2 _ ... cN _  (2N+1 states, _ = blank).
From state s a frame may: stay on s, move to s+1, or jump to s+2 when s+2 is a character that
differs from the character at s (the blank between two equal characters cannot be skipped).
Viterbi keeps the best score for each state per frame and backtracks the best path.
"""
import numpy as np
import torch

from .text import BLANK


def viterbi(log_probs: torch.Tensor, tokens) -> tuple[list[int], float]:
    """log_probs (T, V) log-softmax; tokens list[int] -> (first frame of each token, path score)."""
    lp = log_probs.detach().float().cpu().numpy()
    T, N = lp.shape[0], len(tokens)
    repeats = sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)
    if N == 0 or N + repeats > T:
        raise ValueError(f"cannot align {N} tokens to {T} frames")
    ext = np.full(2 * N + 1, BLANK, dtype=np.int64)
    ext[1::2] = tokens
    S = ext.size
    can_skip = np.zeros(S, dtype=bool)  # may arrive at s from s-2
    can_skip[3::2] = ext[3::2] != ext[1:-2:2]

    NEG = -1e30
    score = np.full(S, NEG)
    score[0], score[1] = lp[0, ext[0]], lp[0, ext[1]]
    back = np.zeros((T, S), dtype=np.int8)  # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        stay = score
        step = np.concatenate([[NEG], score[:-1]])
        skip = np.where(can_skip, np.concatenate([[NEG, NEG], score[:-2]]), NEG)
        cand = np.stack([stay, step, skip])
        back[t] = cand.argmax(0)
        score = cand.max(0) + lp[t, ext]
    end = S - 1 if score[S - 1] >= score[S - 2] else S - 2
    best = float(score[end])
    if best <= NEG / 2:
        raise ValueError("no valid alignment")

    states = np.empty(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        states[t] = s
        s -= int(back[t, s])  # int(): with NumPy 2, int - int8 stays int8 and overflows past state 127
    firsts = [-1] * N
    for t, s in enumerate(states):
        if s % 2 == 1 and firsts[s // 2] < 0:
            firsts[s // 2] = t
    return firsts, best


def durations(first_frames, total_frames: int, n_out_frames: int, ratio: float) -> list[int]:
    """Spike-to-spike: token j lasts from its first frame to the next token's first frame
    (the first token starts at 0, the last runs to the end). Converted to output frames with
    `ratio` (output frames per STT frame); every token gets >= 1 frame and the sum is exact."""
    n = len(first_frames)
    if n > n_out_frames:
        raise ValueError(f"{n} tokens do not fit in {n_out_frames} output frames")
    bounds = [0] + [min(n_out_frames, round(f * ratio)) for f in first_frames[1:]] + [n_out_frames]
    d = [max(0, b - a) for a, b in zip(bounds, bounds[1:])]
    # enforce >= 1 per token by borrowing from the longest tokens
    for i in range(n):
        while d[i] < 1:
            j = max(range(n), key=lambda k: d[k])
            d[j] -= 1
            d[i] += 1
    return d
