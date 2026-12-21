"""Which part of the text front end the TTS word errors come from (4 leaderboard sets, both voices).
For each reference word the ASR got wrong (substituted or deleted, by word alignment after the leaderboard's
normalizer), find the raw token in the sentence and the G2P route that produced its phonemes:
lexicon / letters / suffix / hyphen / net (OOV guess) / none, or 'verbal' when the verbalizer rewrote it (numbers...).
    python benchmarks/wer_sources.py bhole-tts-heart bhole-tts-fenrir"""
import collections, glob, json, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
DEPS = os.path.join(ROOT, "benchmarks", "_deps")  # leaderboard code, judges, test sets (see benchmarks/README.md)
sys.path[:0] = [ROOT, os.path.join(DEPS, "judge_pkgs"), os.path.join(DEPS, "open-tts-leaderboard")]
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
from normalizer.normalizer import EnglishTextNormalizer
from bhole.g2p import build_g2p, _LETTER_NAMES
from bhole.verbalize import verbalize

norm = EnglishTextNormalizer()
g = build_g2p(torch.load("weights/tts.pt", map_location="cpu", weights_only=True)["g2p"], "cpu")


def route(w):
    w = w.replace("’", "'")
    if g._lookup(w):
        return "lexicon"
    if w.lower() in _LETTER_NAMES:
        return "letters"
    if g._suffix(w):
        return "suffix"
    if "-" in w:
        return "hyphen"
    return "net"


def align(ref, hyp):
    """Levenshtein alignment -> list of ref indices that are wrong (sub/del)."""
    n, m = len(ref), len(hyp)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): D[i][0] = i
    for j in range(m + 1): D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, bad, ins = n, m, [], 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i][j] == D[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]: bad.append(i - 1)
            i, j = i - 1, j - 1
        elif i > 0 and D[i][j] == D[i - 1][j] + 1:
            bad.append(i - 1); i -= 1
        else:
            ins += 1; j -= 1
    return bad, ins


by_route, words, ins_total, total = collections.Counter(), collections.Counter(), 0, 0
for name in sys.argv[1:]:
    for m in glob.glob(f"benchmarks/results/tts/{name}/MODEL_*.jsonl"):
        if "gradium" in m:
            continue
        for l in open(m, encoding="utf-8"):
            r = json.loads(l)
            ref, hyp = norm(r["text"]).split(), norm(r.get("pred_text") or "").split()
            bad, ins = align(ref, hyp)
            ins_total += ins; total += len(bad) + ins
            if not bad:
                continue
            raw = re.findall(r"[\w'’\-]+", r["text"])
            vtoks = {t.lower().replace("’", "'"): t for t in re.findall(r"[\w'’\-]+", verbalize(r["text"]))}
            rawl = {t.lower().replace("’", "'").strip("'"): t for t in raw}
            for k in bad:
                w = ref[k]
                if w in rawl:
                    rt = route(rawl[w])
                elif any(c.isdigit() for c in r["text"]) and w in vtoks:
                    rt = "verbal"
                elif w in vtoks:
                    rt = route(vtoks[w])
                else:
                    rt = "normalizer-mismatch"
                by_route[rt] += 1
                words[(w, rt)] += 1
print(f"errors: {total} (insertions {ins_total})")
for k, v in by_route.most_common():
    print(f"  {k:20s} {v:4d}  {100 * v / total:.0f}%")
print("\ntop words:")
for (w, rt), v in words.most_common(70):
    print(f"  {v:3d}  {w:18s} {rt}")
