"""Built-in language model for the fine-tuned STT: train the character GRU, tune gamma/beta on a mixed dev set
(LibriSpeech dev-clean + unused AMI + unused VoxPopuli clips, human labels), save it inside the STT file.
    python recipes/train_charlm.py   -> runs/stt_final/bhole_stt.pt  (log: stdout)"""
import json, os, random, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); os.chdir(ROOT)

STT_IN = os.environ.get("STT_IN", "runs/stt_ft/bhole_stt.pt")
OUT = os.environ.get("STT_OUT", "runs/stt_final/bhole_stt.pt")
BLOB = "runs/stt_final/charlm.pt"
GRID = [(g, b) for g in (0.2, 0.35, 0.5, 0.7, 1.0) for b in (0.0, 1.0, 2.0)]
_W = {}


def _init(blob_path):
    import torch
    from bhole import nlm
    torch.set_num_threads(1)
    _W["clm"] = nlm.load(torch.load(blob_path, weights_only=True))


def _decode(args):
    from bhole.lm import BeamDecoder
    lp, g, b = args
    return BeamDecoder(clm=_W["clm"], gamma=g, beta=b, beam=16).decode(lp)


def main():
    import multiprocessing as mp
    import torch
    from bhole import nlm
    from bhole.lm import read_corpus
    from bhole.stt import collect_log_probs, load_stt, save_inference, wer
    from bhole.text import normalize
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    say = lambda m: print(f"[{time.strftime('%H:%M')}] {m}", flush=True)

    # ---- dev set: human-labelled clips never used in training
    used = {json.loads(l)["path"] for f in ("data/stt500_todo.jsonl", "data/stt500_libri.jsonl", "data/stt_ft50.jsonl")
            for l in open(f, encoding="utf-8")}
    rng = random.Random(7)
    pick = lambda f, n: rng.sample([r for r in map(json.loads, open(f, encoding="utf-8"))
                                    if r["path"] not in used and 1.0 < r["duration"] < 20], n)
    dev = pick("data/bhole_stt_dev-clean.jsonl", 200) + pick("data/stt_extra/ami.jsonl", 200) + \
          pick("data/stt_extra/voxpopuli.jsonl", 200)
    refs = [normalize(r["text"]) for r in dev]

    # ---- corpus: book text + the training transcripts (conversational / parliament style), x3
    if not os.path.exists(BLOB):
        lines = read_corpus("data/librispeech-lm-norm.txt.gz", every=20)
        conv = [normalize(json.loads(l)["text"]) for f in ("data/stt500_train.jsonl", "data/stt_ft50.jsonl")
                for l in open(f, encoding="utf-8")]
        devset = set(refs)
        lines = [l for l in lines + conv * 3 if l and l not in devset]
        say(f"charlm corpus {len(lines)} lines, {sum(map(len, lines)) / 1e6:.0f}M chars")
        clm = nlm.train_charlm(lines, steps=30000, batch=128, length=256, lr=2e-3, device="cuda",
                               log=lambda m: say(m), d=320, layers=2, emb=64)
        say(f"charlm {sum(p.numel() for p in clm.parameters()) / 1e6:.2f}M params | dev bits/char "
            f"{nlm.bits_per_char(clm, refs[:300]):.3f}")
        torch.save(nlm.save(clm), BLOB)

    # ---- tune gamma / beta on the dev set
    stt, fe = load_stt(STT_IN, "cuda")
    lps = collect_log_probs(stt, fe, dev, device="cuda")
    from bhole.text import VOCAB
    def argmax_text(lp):
        out, prev = [], -1
        for i in lp.argmax(-1).tolist():
            if i != prev and i != 0:
                out.append(VOCAB[i])
            prev = i
        return " ".join("".join(out).split())
    best = (wer(refs, [argmax_text(x) for x in lps]), None, None)
    say(f"dev WER greedy {best[0] * 100:.2f}%")
    with mp.get_context("spawn").Pool(8, initializer=_init, initargs=(BLOB,)) as pool:
        for g, b in GRID:
            hyps = pool.map(_decode, [(x, g, b) for x in lps], chunksize=8)
            w = wer(refs, hyps)
            say(f"dev WER gamma {g} beta {b}: {w * 100:.2f}%")
            if w < best[0]:
                best = (w, g, b)
    say(f"best: {best}")
    blob = torch.load(BLOB, weights_only=True)
    if best[1] is not None:
        blob["params"] = {"gamma": best[1], "beta": best[2]}
        ck = torch.load(STT_IN, map_location="cpu", weights_only=True)
        torch.save(dict(ck, charlm=blob), OUT)
    else:  # the LM did not help on dev: ship without it
        import shutil; shutil.copy(STT_IN, OUT)
    say(f"saved {OUT}")


if __name__ == "__main__":
    main()
