"""Generates bhole-stt.ipynb and bhole-tts.ipynb.   python tools/build_notebooks.py [out_dir]"""
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def notebook(cells, path):
    nb = {"cells": [], "nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}}
    for i, (kind, src) in enumerate(cells):
        src = src.strip("\n")
        c = {"cell_type": kind, "id": f"c{i}", "metadata": {}, "source": src.splitlines(True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        nb["cells"].append(c)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
    print("wrote", path)


COMMON_SETUP = r'''
import os, sys, json, subprocess, glob, shutil
KAGGLE = os.path.isdir("/kaggle/working")
FOREGROUND = False   # False: training runs as a detached job (survives browser/kernel disconnects)
if KAGGLE:
    # code: the uploaded bhole_upload dataset; results: /kaggle/working (kept by "Save Version");
    # audio: /tmp (deleted automatically when the session ends - nothing big is kept)
    BASE_DIR, DATA_DIR = "/kaggle/working", "/tmp/bhole_data"
    code = [os.path.dirname(os.path.dirname(p)) for d in range(4)
            for p in glob.glob("/kaggle/input/" + "*/" * d + "bhole/__init__.py")
            if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "bhole-stt.ipynb"))]
    if not code:
        raise SystemExit("add your bhole_upload dataset to this notebook (Add Input -> Your Datasets)")
    for name in ("bhole", "tests"):   # always the newest uploaded code
        shutil.copytree(os.path.join(code[0], name), os.path.join(BASE_DIR, name), dirs_exist_ok=True)
    # resume: bring back runs/, models and features from an attached previous version of this notebook
    for prev in [os.path.dirname(p) for d in range(3) for p in glob.glob("/kaggle/input/" + "*/" * d + "runs")]:
        for name in os.listdir(prev):
            src, dst = os.path.join(prev, name), os.path.join(BASE_DIR, name)
            if name not in ("bhole", "tests") and not os.path.exists(dst):
                (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
                print("restored", name)
    for p in glob.glob(os.path.join(BASE_DIR, "**", "*.pid"), recursive=True):
        os.remove(p)   # pids from an old session's machine: nothing runs yet in a new session
else:
    BASE_DIR = os.getcwd()                  # the folder that contains the bhole/ package
    DATA_DIR = os.path.join(BASE_DIR, "data")
sys.path.insert(0, BASE_DIR)
os.chdir(BASE_DIR)
'''

LAUNCH_HELPER = r'''
def launch(module, cfg, run_dir, name="train"):
    """Write cfg to run_dir/<name>.json and start `python -m module`. Rerunning resumes, never duplicates."""
    from bhole import jobs
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f"{name}.json")
    with open(path, "w") as f:
        json.dump(cfg, f, indent=1)
    cmd = [sys.executable, "-m", module, "--config", path]
    if FOREGROUND:
        subprocess.run(cmd, cwd=BASE_DIR, check=True)
    else:
        jobs.start(cmd, run_dir, name)


def show(run_dir, name="train", keys=("loss",), lines=12):
    """Job status, last log lines and a small loss plot."""
    from bhole import jobs, data
    st = jobs.status(run_dir, name, lines=lines)
    print(f"running: {st['running']}  (pid {st['pid']})\n{st['tail']}")
    mp = os.path.join(run_dir, "metrics.jsonl")
    if not os.path.exists(mp):
        return
    m = data.read_jsonl(mp)
    try:
        import matplotlib.pyplot as plt
    except Exception as e:  # missing, or built for a different NumPy
        print(f"(no plot: matplotlib unavailable - {type(e).__name__}; try: pip install -U matplotlib)")
        return
    series = [k for k in keys if any(k in r for r in m)]
    if series:
        fig, axes = plt.subplots(1, len(series), figsize=(5 * len(series), 3))
        for ax, k in zip(axes if len(series) > 1 else [axes], series):
            pts = [(r["step"], r[k]) for r in m if k in r]
            ax.plot(*zip(*pts)); ax.set_title(k); ax.set_xlabel("step")
        plt.tight_layout(); plt.show()
'''

# ====================================================================== bhole-stt
stt_cells = [
("markdown", r'''
# bhole-stt — speech-to-text from scratch on the Bhole block

Train **Bhole-STT** (~7.5M params, characters + CTC, greedy decoding) on the full **LibriSpeech 960 h**,
then evaluate it and compare it with Whisper-tiny, Whisper-tiny.en, Moonshine-tiny and the `tail-stt` baseline.
No pretrained weights are used for training or inference — comparison models are downloaded only in the benchmark cell.

**Run order:** Cell 0 → 1 (downloads ≈ 60 GB) → 2 → 3 (tests) → 4 (starts training, ≈ 34 h, detached) → 5 (check progress any time) → 6 → 7 → 8.
If the server restarts, run Cell 0 and Cell 4 again: training resumes from the last checkpoint.
The finished model is `bhole_stt.pt`; `bhole-tts.ipynb` needs it for alignment.

**On Kaggle (free GPU):** upload `bhole_upload.zip` as a Dataset → New Notebook → Add Input → that dataset
(+ a LibriSpeech / LibriTTS-R dataset if you find one, so nothing is downloaded) → Settings: GPU T4 x2, Internet on →
**Save Version → Save & Run All**. Each run trains ≤ 9.5 h and saves everything to the output.
Next session: Add Input → *Your Work* → this notebook's latest version, then Save & Run All again — it resumes.
Audio lives in `/tmp` and disappears when the session ends.
'''),
("code", "# Cell 0 — config\n" + COMMON_SETUP + r'''
!{sys.executable} -m pip install -q soundfile pytest matplotlib

RUN_DIR = os.path.join(BASE_DIR, "runs", "bhole_stt")

def stt_model_path():
    """Newest finished model (v2 from Cell 12 if it exists, else v1), otherwise the best checkpoint so far."""
    for p in (os.path.join(BASE_DIR, "bhole_stt_v2.pt"), STT["out"]):
        if os.path.exists(p):
            print(f"using {os.path.basename(p)}")
            return p
    best = os.path.join(RUN_DIR, "best.pt")
    if os.path.exists(best):
        print(f"training not finished - using the best checkpoint so far: {best}")
        return best
    raise SystemExit("no model yet - the first checkpoint is saved at the first dev check (step 5000)")

TRAIN_SETS = ["train-clean-100", "train-clean-360", "train-other-500"]   # 960 h
EVAL_SETS = ["dev-clean", "dev-other", "test-clean", "test-other"]
STT = {
    "run_dir": RUN_DIR,
    "train_manifest": os.path.join(DATA_DIR, "bhole_stt_train.jsonl"),
    "dev_manifest": os.path.join(DATA_DIR, "bhole_stt_dev-clean.jsonl"),
    "out": os.path.join(BASE_DIR, "bhole_stt.pt"),
    "model": {"d": 176, "n": 16, "heads": 4, "window": 32, "dropout": 0.1},
    "steps": 150_000,            # upper bound; fit_to_budget shrinks it to what fits in max_seconds
    "fit_to_budget": True, "calib_steps": 500,
    "max_seconds": 34 * 3600,
    "batch_seconds": 1200,       # padded audio seconds per batch — lower if CUDA runs out of memory
    "max_batch": 128, "lr": 1.5e-3, "warmup": 5000, "speed_perturb": True,
    "eval_every": 5000, "save_every": 1000, "num_workers": 12,
}
if KAGGLE:   # free GPU (16 GB, 4 CPUs, 12 h sessions): 460 h of data, 20 h total over 2 sessions
    TRAIN_SETS = ["train-clean-100", "train-clean-360"]
    STT.update(batch_seconds=400, max_batch=64, lr=1e-3, num_workers=4,
               max_seconds=20 * 3600, session_seconds=9.5 * 3600)
import torch
if not KAGGLE and not torch.cuda.is_available():   # laptop CPU: 100 h, ~6 days, resumes after a reboot
    TRAIN_SETS = ["train-clean-100"]
    EVAL_SETS = ["dev-clean", "test-clean"]
    STT.update(batch_seconds=120, max_batch=16, lr=1e-3, warmup=3000, num_workers=2,
               max_seconds=6 * 24 * 3600, eval_every=2000, dev_subset=300)
elif not KAGGLE and torch.cuda.get_device_properties(0).total_memory < 20e9:   # laptop GPU, e.g. RTX 5070 8 GB
    STT.update(batch_seconds=400, max_batch=64, num_workers=6)
''' + LAUNCH_HELPER),
("code", r'''
# Cell 1 — download LibriSpeech (skips what is already extracted)
import shutil
from pathlib import Path
from bhole import corpora

LS = Path(DATA_DIR) / "LibriSpeech"
for sub in TRAIN_SETS + EVAL_SETS:
    corpora.get_openslr(12, [f"{sub}.tar.gz"], DATA_DIR, LS / sub, marker="*/*/*.trans.txt")
print(f"free disk: {shutil.disk_usage(DATA_DIR).free / 1e9:.0f} GB")
'''),
("code", r'''
# Cell 2 — manifests: one JSON line per utterance {path, text, speaker, duration}
from bhole import corpora, data

def build(name, subsets, path=None):
    path = path or os.path.join(DATA_DIR, f"bhole_stt_{name}.jsonl")
    if os.path.exists(path):
        rows = data.read_jsonl(path)
    else:
        rows = corpora.add_durations(corpora.librispeech_rows(LS, subsets))
        data.write_jsonl(path, rows)
    print(f"{name:12s} {len(rows):7d} utts {sum(r['duration'] for r in rows) / 3600:7.1f} h")

build("train", TRAIN_SETS, STT["train_manifest"])
for s in EVAL_SETS:
    build(s, [s])
'''),
("code", r'''
# Cell 3 — unit tests (about 30 s; all must pass before training)
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=BASE_DIR, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
assert r.returncode == 0, "tests failed — fix before training"
'''),
("code", r'''
# Cell 4 — train (detached; safe to close the browser). Rerun this cell to resume after a restart.
launch("bhole.train_stt", STT, RUN_DIR)
if KAGGLE:   # keep the session alive until this session's share of training is saved
    from bhole import jobs; jobs.wait(RUN_DIR, "train")
'''),
("code", r'''
# Cell 5 — progress (run any time). Uncomment the last line to follow the log live.
show(RUN_DIR, keys=("loss", "dev_wer"))
# from bhole import jobs; jobs.wait(RUN_DIR, "train")
'''),
("code", r'''
# Cell 6 — evaluate bhole_stt.pt on dev/test clean+other
import torch
from bhole import data
from bhole.stt import evaluate, load_stt

device = "cuda" if torch.cuda.is_available() else "cpu"
model, fe = load_stt(stt_model_path(), device)
results = {}
for s in EVAL_SETS:
    rows = data.read_jsonl(os.path.join(DATA_DIR, f"bhole_stt_{s}.jsonl"))
    ev = evaluate(model, fe, rows, device, amp_dtype=torch.bfloat16 if device == "cuda" else None)
    results[s] = {k: ev[k] for k in ("wer", "cer", "n")}
    print(f"{s:11s} WER {ev['wer'] * 100:5.2f}%  CER {ev['cer'] * 100:5.2f}%  ({ev['n']} utts)")
    for _, ref, hyp in ev["pairs"][:2]:
        print(f"    REF {ref}\n    HYP {hyp}")
json.dump(results, open(os.path.join(RUN_DIR, "eval.json"), "w"), indent=1)
'''),
("code", r'''
# Cell BENCH-EXT — compare with Whisper-tiny / tiny.en / Moonshine-tiny / tail-stt (downloads those ONLY here)
# Fairness: same test sets for all; utterances > 30 s dropped for all (Whisper's window); WER reported with
# our normaliser AND Whisper's English normaliser; greedy decoding for every model.
# Best run after training finishes (it shares the GPU and takes a while).
import importlib.metadata as md
try:
    _tv = tuple(int(x) for x in md.version("transformers").split(".")[:2])
except md.PackageNotFoundError:
    _tv = (0, 0)
if _tv < (4, 48):   # Moonshine needs transformers >= 4.48; <5 keeps it compatible with torch 2.5
    !{sys.executable} -m pip install -q "transformers>=4.48,<5"
import time, torch
from bhole import data
from bhole.audio import load
from bhole.stt import load_stt, transcribe, wer
from bhole.text import normalize
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, WhisperTokenizer
from transformers.utils import logging as hf_logging
hf_logging.set_verbosity_error()   # hide the repeated max_length/max_new_tokens notices

device = "cuda" if torch.cuda.is_available() else "cpu"
wtok = WhisperTokenizer.from_pretrained("openai/whisper-tiny")
NORMS = {"bhole_norm": normalize, "whisper_norm": wtok.normalize}
SETS = ["test-clean", "test-other"]
tests = {s: [r for r in data.read_jsonl(os.path.join(DATA_DIR, f"bhole_stt_{s}.jsonl")) if r["duration"] <= 30] for s in SETS}
clip = min(tests["test-clean"], key=lambda r: abs(r["duration"] - 10))   # ~10 s clip for CPU speed

def cpu_rtf(fn, wav):
    fn(wav)  # warm-up
    t = time.perf_counter()
    for _ in range(3):
        fn(wav)
    return (time.perf_counter() - t) / 3 / (wav.numel() / 16000)

def hf_system(mid):
    proc = AutoProcessor.from_pretrained(mid)
    m = AutoModelForSpeechSeq2Seq.from_pretrained(mid).eval()
    kw = {"language": "en", "task": "transcribe"} if mid == "openai/whisper-tiny" else {}
    def run(wavs, dev):
        m.to(dev)
        # Whisper needs its fixed 30 s window (default padding); Moonshine takes variable length
        pad = {"padding": True} if "moonshine" in mid else {}
        inp = proc([w.numpy() for w in wavs], sampling_rate=16000, return_tensors="pt", **pad)
        inp = {k: v.to(dev) for k, v in inp.items()}
        if "moonshine" in mid:
            kw2 = {"max_new_tokens": int(max(w.numel() for w in wavs) / 16000 * 6.5) + 10}
        else:
            kw2 = kw
        with torch.no_grad():
            out = m.generate(**inp, **kw2)
        return proc.batch_decode(out, skip_special_tokens=True)
    return run, sum(p.numel() for p in m.parameters())

def bhole_system(path):
    m, fe = load_stt(path, "cpu")
    def run(wavs, dev):
        m.to(dev); fe.to(dev)
        return [transcribe(m, fe, w, dev) for w in wavs]
    return run, sum(p.numel() for p in m.parameters())

systems = {"Bhole-STT (ours)": lambda: bhole_system(stt_model_path()),
           "Whisper-tiny": lambda: hf_system("openai/whisper-tiny"),
           "Whisper-tiny.en": lambda: hf_system("openai/whisper-tiny.en"),
           "Moonshine-tiny": lambda: hf_system("UsefulSensors/moonshine-tiny")}
if os.path.exists(os.path.join(BASE_DIR, "stt_scratch", "inference.pt")):
    def tail_system():
        import tiny_stt
        m, fe = tiny_stt.load_model(os.path.join(BASE_DIR, "stt_scratch", "inference.pt"), "cpu")
        def run(wavs, dev):
            m.to(dev); fe.to(dev)
            return [tiny_stt.transcribe(m, fe, w, dev) for w in wavs]
        return run, sum(p.numel() for p in m.parameters())
    systems["tail-stt Conformer (baseline)"] = tail_system

table = {}
for name, make in systems.items():
    run, n_params = make()
    row = {"params_M": round(n_params / 1e6, 2)}
    for s, rows in tests.items():
        rows = sorted(rows, key=lambda r: r["duration"])
        hyps = []
        for i in range(0, len(rows), 32):
            hyps += run([load(r["path"], 16000) for r in rows[i:i + 32]], device)
        for nk, nf in NORMS.items():
            row[f"{s} WER% ({nk})"] = round(100 * wer([nf(r["text"]) for r in rows], [nf(h) for h in hyps]), 2)
    # Fixed 4 threads for every model = a typical laptop. os.cpu_count() reports the whole host on a shared
    # server (often 100+ cores) while the container only gets a few, and oversubscribing makes CPU timing ~20x slower.
    torch.set_num_threads(4)
    row["CPU RTF (4 threads)"] = round(cpu_rtf(lambda w: run([w], "cpu"), load(clip["path"], 16000)), 4)
    table[name] = row
    print(name, row, flush=True)

json.dump(table, open(os.path.join(BASE_DIR, "benchmark_bhole_stt.json"), "w"), indent=1)
try:
    import pandas as pd
    display(pd.DataFrame(table).T)
except Exception:   # pandas missing or built for another NumPy - the printed rows above are the result
    pass
# Out-of-domain check: put your own recordings in my_recordings/ as name.wav + name.txt and rerun.
'''),
("code", r'''
# Cell 8 — transcribe your own files on CPU (any sample rate / stereo is fine)
import time, torch
from bhole.audio import load
from bhole.stt import load_stt, transcribe
torch.set_num_threads(4)   # laptop-like; see the note in the benchmark cell
t = time.perf_counter()
m, fe = load_stt(stt_model_path(), "cpu")
print(f"model load: {time.perf_counter() - t:.2f} s (once per program, not per file)")
for f in ["hello_full.wav", "bench_1.wav", "bench_3.wav"]:
    p = os.path.join(BASE_DIR, f)
    if os.path.exists(p):
        wav = load(p, 16000)
        transcribe(m, fe, wav)   # warm-up: the first call is always slower
        t = time.perf_counter(); text = transcribe(m, fe, wav); dt = time.perf_counter() - t
        print(f"{f} ({wav.numel() / 16000:.1f} s audio) -> {dt:.3f} s: {text}")
# or from a terminal:  python -m bhole.cli stt --model bhole_stt.pt --audio my.wav
'''),
("markdown", r'''
## Better accuracy: beam search + our own word language model

The acoustic model spells letter by letter, so many of its errors are spelling-level ("there" / "their").
Cells 9–11 add a **word 3-gram language model** (Kneser-Ney, built from scratch with numpy — `bhole/lm.py`)
and a **CTC beam-search decoder** that combines the two. No retraining and no outside model:
the LM is counted from the free LibriSpeech text corpus (books *not* used in dev/test) plus our training transcripts.

Cell 12 (optional, ≈ 10 h on the A100) continues training the acoustic model from `bhole_stt.pt` with a fresh learning-rate cycle.
'''),
("code", r'''
# Cell 9 — build the word language model -> bhole_lm.npz (download ≈ 1.4 GB once, build ≈ 10-20 min on CPU)
from bhole import corpora, data
from bhole import lm as rlm
from bhole.text import normalize

LM_PATH = os.path.join(BASE_DIR, "bhole_lm.npz")
LM_CFG = {"every": 20,            # use every 20th sentence of the 800M-word corpus (≈ 40M words); lower = bigger LM
          "vocab_size": 200_000, "min_count2": 2, "min_count3": 2}   # higher min counts = smaller file
if not os.path.exists(LM_PATH):
    gz = corpora.fetch([f"{m}/11/librispeech-lm-norm.txt.gz" for m in corpora.OPENSLR_MIRRORS],
                       os.path.join(DATA_DIR, "librispeech-lm-norm.txt.gz"))
    lines = rlm.read_corpus(gz, every=LM_CFG["every"])
    lines += [normalize(r["text"]) for r in data.read_jsonl(STT["train_manifest"])]
    print(f"{len(lines):,} sentences")
    lm = rlm.build_lm(lines, LM_CFG["vocab_size"], LM_CFG["min_count2"], LM_CFG["min_count3"], log=print)
    lm.save(LM_PATH)
    del lines, lm
print(f"{LM_PATH}: {os.path.getsize(LM_PATH) / 1e6:.1f} MB")
'''),
("code", r'''
# Cell 10 — tune the LM weight on dev, then score every set: greedy vs beam search + LM
import random, torch
from bhole.lm import WordLM, decode_many
from bhole.stt import collect_log_probs, greedy, load_stt, wer, cer

device = "cuda" if torch.cuda.is_available() else "cpu"
WORKERS = 8
model, fe = load_stt(stt_model_path(), device)
lm = WordLM.load(LM_PATH)
print("LM:", lm.size_info())

# run the network once per set; decoding with different settings then only needs the CPU
LP = {}
for s in EVAL_SETS:
    rows = data.read_jsonl(os.path.join(DATA_DIR, f"bhole_stt_{s}.jsonl"))
    LP[s] = (collect_log_probs(model, fe, rows, device, amp_dtype=torch.bfloat16 if device == "cuda" else None),
             [normalize(r["text"]) for r in rows])

# tune alpha (LM weight) and beta (word bonus) on 300 dev-clean + 300 dev-other utterances
rng = random.Random(0)
tune_lp, tune_ref = [], []
for s in [s for s in ("dev-clean", "dev-other") if s in LP]:
    for i in rng.sample(range(len(LP[s][0])), min(300, len(LP[s][0]))):
        tune_lp.append(LP[s][0][i]); tune_ref.append(LP[s][1][i])
best = None
for alpha in (0.3, 0.5, 0.7, 0.9, 1.2):
    for beta in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        w = wer(tune_ref, decode_many(tune_lp, lm, alpha, beta, beam=16, workers=WORKERS))
        print(f"alpha {alpha:.1f} beta {beta:.1f}: dev WER {100 * w:.2f}%")
        if best is None or w < best[0]:
            best = (w, alpha, beta)
lm.params = {"alpha": best[1], "beta": best[2]}
lm.save(LM_PATH)   # the tuned weights travel with the LM file
print(f"best: alpha {best[1]} beta {best[2]}")

results = {}
for s in EVAL_SETS:
    lps, refs = LP[s]
    g = [greedy(torch.from_numpy(x)[None], torch.tensor([len(x)]))[0] for x in lps]
    b = decode_many(lps, lm, beam=16, workers=WORKERS)
    results[s] = {"greedy_wer": wer(refs, g), "lm_wer": wer(refs, b), "lm_cer": cer(refs, b)}
    print(f"{s:11s} greedy WER {100 * results[s]['greedy_wer']:5.2f}%  ->  beam+LM WER {100 * results[s]['lm_wer']:5.2f}%"
          f"  (CER {100 * results[s]['lm_cer']:.2f}%)")
json.dump(results, open(os.path.join(RUN_DIR, "eval_lm.json"), "w"), indent=1)
'''),
("code", r'''
# Cell 11 — CPU speed with the LM, and side-by-side with the benchmark models (if Cell 7 was run)
import time, torch
from bhole.audio import load
from bhole.lm import BeamDecoder, WordLM
from bhole.stt import load_stt, transcribe

torch.set_num_threads(4)
m, fe = load_stt(stt_model_path(), "cpu")
dec = BeamDecoder(WordLM.load(LM_PATH))
rows = data.read_jsonl(os.path.join(DATA_DIR, "bhole_stt_test-clean.jsonl"))
clip = min(rows, key=lambda r: abs(r["duration"] - 10))
wav = load(clip["path"], 16000)
for name, d in (("greedy", None), ("beam+LM", dec)):
    transcribe(m, fe, wav, decoder=d)
    t = time.perf_counter()
    for _ in range(3):
        text = transcribe(m, fe, wav, decoder=d)
    dt = (time.perf_counter() - t) / 3
    print(f"{name:8s} {dt:.3f} s for {clip['duration']:.1f} s of audio (RTF {dt / clip['duration']:.3f}): {text}")
print("REF     ", normalize(clip["text"]))

bench = os.path.join(BASE_DIR, "benchmark_bhole_stt.json")
if os.path.exists(bench):
    print("\nWER% (whisper normaliser)          test-clean  test-other")
    for name, row in json.load(open(bench)).items():
        print(f"{name:34s} {row.get('test-clean WER% (whisper_norm)', float('nan')):9.2f} {row.get('test-other WER% (whisper_norm)', float('nan')):10.2f}")
    print(f"{'Bhole-STT + LM (ours, our norm)':34s} {100 * results['test-clean']['lm_wer']:9.2f} {100 * results['test-other']['lm_wer']:10.2f}")
# terminal:  python -m bhole.cli stt --model bhole_stt.pt --lm bhole_lm.npz --audio my.wav
'''),
("code", r'''
# Cell 12 — OPTIONAL: continue training from bhole_stt.pt (fresh LR cycle, ≈ 10 h, detached) -> bhole_stt_v2.pt
# When it finishes, Cells 6-11 automatically use bhole_stt_v2.pt; rerun Cell 10 to re-tune the LM weight.
# It can run at the same time as the TTS jobs (all three fit on one A100; each gets a bit slower).
STT2 = {**STT, "run_dir": os.path.join(BASE_DIR, "runs", "bhole_stt_v2"), "out": os.path.join(BASE_DIR, "bhole_stt_v2.pt"),
        "init": STT["out"], "steps": 150_000, "lr": 6e-4, "warmup": 2000, "max_seconds": 14 * 3600}
if KAGGLE:
    print("skipped on Kaggle (no spare GPU hours)")
else:
    launch("bhole.train_stt", STT2, STT2["run_dir"])
# progress:  show(STT2["run_dir"], keys=("loss", "dev_wer"))
'''),
("code", r'''
# Cell CLEAN — delete the downloaded audio once training is done (models, runs and results are kept)
from bhole import jobs
if os.path.exists(STT["out"]) and not jobs.status(RUN_DIR, "train")["running"]:
    for p in glob.glob(os.path.join(DATA_DIR, "*")):
        if not p.endswith(".jsonl"):
            (os.unlink if os.path.islink(p) or os.path.isfile(p) else shutil.rmtree)(p)
            print("deleted", p)
else:
    print("training not finished - keeping the data")
'''),
]

# ====================================================================== bhole-tts
tts_cells = [
("markdown", r'''
# bhole-tts — multi-speaker text-to-speech from scratch on the Bhole block

1. Download **LibriTTS-R** (clean-100 + clean-360, ≈ 245 h, ≈ 1,150 voices, 24 kHz).
2. **Align with our own Bhole-STT** (`bhole_stt.pt` from `bhole-stt.ipynb`) — no outside aligner, no phonemizer.
3. Train the **acoustic model** (text + speaker → mel, ≈ 5.6M) and the **vocoder** (mel → audio, ≈ 1.7M) *at the same time* on the A100 (≈ 12 h each, detached).
4. Pack into `bhole_tts.pt`, synthesize voices, and score intelligibility with an independent judge (Whisper-tiny).

**Run order:** 0 → 1 → 2 → 3 → 4 (starts both trainings) → 5 (progress, any time) → 6 → 7 → 8.
After a restart: run Cell 0 then Cell 4 again — both jobs resume.

**On Kaggle (free GPU):** upload `bhole_upload.zip` as a Dataset → New Notebook → Add Input → that dataset
(+ a LibriSpeech / LibriTTS-R dataset if you find one, so nothing is downloaded) → Settings: GPU T4 x2, Internet on →
**Save Version → Save & Run All**. Each run trains ≤ 9.5 h and saves everything to the output.
Next session: Add Input → *Your Work* → this notebook's latest version, then Save & Run All again — it resumes.
Audio lives in `/tmp` and disappears when the session ends.
Also attach your finished **bhole-stt** notebook's output (it has `bhole_stt.pt`).
'''),
("code", "# Cell 0 — config\n" + COMMON_SETUP + r'''
!{sys.executable} -m pip install -q soundfile pytest matplotlib

TTS_DATA = os.path.join(DATA_DIR, "LibriTTS_R")
TRAIN_SUBSETS = ["train-clean-100", "train-clean-360"]
TEST_SUBSET = "test-clean"
STT_MODEL = os.path.join(BASE_DIR, "bhole_stt.pt")
FEAT_DIR = os.path.join(BASE_DIR, "features_bhole_tts")
TTS_RUN = os.path.join(BASE_DIR, "runs", "bhole_tts")
VOC_RUN = os.path.join(BASE_DIR, "runs", "bhole_voc")
PREP = {"stt": STT_MODEL, "min_score": -2.0, "num_workers": 4, "shards": 4,
        "min_seconds": 1.0, "max_seconds": 15.0}
TTS = {
    "run_dir": TTS_RUN, "out": os.path.join(TTS_RUN, "acoustic.pt"),
    "train_manifest": os.path.join(FEAT_DIR, "train.jsonl"), "dev_manifest": os.path.join(FEAT_DIR, "dev.jsonl"),
    "speakers": os.path.join(FEAT_DIR, "speakers.json"),
    "model": {"d": 160, "enc": 4, "dec": 6, "spk_dim": 128, "heads": 4, "window": 32},
    "steps": 200_000, "fit_to_budget": True, "max_seconds": 12 * 3600,
    "batch_frames": 40_000, "max_batch": 64, "lr": 1e-3, "warmup": 4000, "num_workers": 6,
}
VOC = {
    "run_dir": VOC_RUN, "out": os.path.join(VOC_RUN, "vocoder.pt"),
    "train_manifest": os.path.join(FEAT_DIR, "voc_train.jsonl"),
    "model": {"d": 128, "n": 6, "heads": 4, "window": 32},
    "steps": 500_000, "fit_to_budget": True, "max_seconds": 12 * 3600,
    "batch_size": 32, "segment": 8192, "gan_start": 20_000, "num_workers": 6,
}
TTS_MODEL = os.path.join(BASE_DIR, "bhole_tts.pt")
if KAGGLE:   # free GPU: clean-100 only (~54 h, ~250 voices) so features fit /kaggle/working; 20 h over 2 sessions
    TRAIN_SUBSETS = ["train-clean-100"]
    PREP.update(num_workers=2, shards=2)
    TTS.update(batch_frames=20_000, max_batch=32, num_workers=2, max_seconds=20 * 3600, session_seconds=9 * 3600)
    VOC.update(batch_size=16, num_workers=2, max_seconds=20 * 3600, session_seconds=9 * 3600)
import torch
if not KAGGLE and not torch.cuda.is_available():
    # laptop CPU (measured: acoustic ~8 s/step at 16k frames; vocoder 0.2 s/step before the GAN, 5.3 s after):
    # acoustic model for up to 4 days; vocoder only its fast pre-GAN phase (stops at gan_start). Its GAN phase
    # is ~25x too slow on a CPU - finish it on a GPU with VOC.update(steps=..., fit_to_budget=False); it resumes.
    TRAIN_SUBSETS = ["train-clean-100"]
    PREP.update(num_workers=2, shards=1)
    TTS.update(batch_frames=16_000, max_batch=32, num_workers=2, max_seconds=4 * 24 * 3600, eval_every=2000)
    VOC.update(steps=VOC["gan_start"], fit_to_budget=False, batch_size=16, num_workers=1, max_seconds=4 * 24 * 3600)
if not os.path.exists(STT_MODEL):
    print("note: bhole_stt.pt is not finished yet - Cells 1-2 (download) can run now, Cell 3 needs it")
''' + LAUNCH_HELPER),
("code", r'''
# Cell 1 — download LibriTTS-R (openslr 141; skips what is already extracted)
# Unpacks while downloading (the .tar.gz never sits on disk) and stores audio as lossless FLAC.
# Disk needed: ~1 GB test + ~5 GB clean-100 + ~18 GB clean-360, then ~16 GB of features in Cell 3.
# Short on disk? Delete data/*.tar.gz and data/*.part first, or set TRAIN_SUBSETS = ["train-clean-100"].
from pathlib import Path
from bhole import corpora

for f in glob.glob(os.path.join(DATA_DIR, "*.part")):
    os.remove(f); print("removed leftover", f)
print(f"free disk: {shutil.disk_usage(DATA_DIR).free / 1e9:.0f} GB")
for sub in [TEST_SUBSET] + TRAIN_SUBSETS:
    corpora.get_openslr(141, [f"{sub.replace('-', '_')}.tar.gz", f"{sub}.tar.gz"], DATA_DIR, Path(TTS_DATA) / sub,
                        to_flac=True, marker="*/*/*.normalized.txt")
print(f"free disk: {shutil.disk_usage(DATA_DIR).free / 1e9:.0f} GB")
'''),
("code", r'''
# Cell 2 — manifests {path, text, speaker, duration}
from bhole import corpora, data

def build(name, subsets):
    path = os.path.join(DATA_DIR, f"bhole_tts_{name}.jsonl")
    if not os.path.exists(path):
        rows = corpora.add_durations(corpora.libritts_rows(TTS_DATA, subsets))
        rows = [r for r in rows if PREP["min_seconds"] <= r["duration"] <= PREP["max_seconds"]]
        data.write_jsonl(path, rows)
    rows = data.read_jsonl(path)
    print(f"{name:6s} {len(rows):7d} utts {sum(r['duration'] for r in rows) / 3600:6.1f} h "
          f"{len({r['speaker'] for r in rows})} speakers")
    return path

TRAIN_ROWS = build("train", TRAIN_SUBSETS)
TEST_ROWS = build("test", [TEST_SUBSET])
'''),
("code", r'''
# Cell 3 — align with our own STT -> durations + pitch + mel features (GPU, parallel shards)
import hashlib
from bhole import corpora, data, jobs

if not os.path.exists(STT_MODEL):
    raise SystemExit("bhole_stt.pt does not exist yet - finish bhole-stt.ipynb training first "
                     "(the aligner must be the finished model, not a mid-training checkpoint)")
rows = data.read_jsonl(TRAIN_ROWS)
os.makedirs(FEAT_DIR, exist_ok=True)
n, k = len(rows), PREP["shards"]
bounds = [(i * n // k, (i + 1) * n // k) for i in range(k)]
if not os.path.exists(os.path.join(FEAT_DIR, "features.jsonl")):
    for s, e in bounds:
        cfg = {"stt": PREP["stt"], "manifest": TRAIN_ROWS, "out_dir": FEAT_DIR, "min_score": PREP["min_score"],
               "num_workers": PREP["num_workers"], "start": s, "end": e}
        path = os.path.join(FEAT_DIR, f"prep_{s}.json"); json.dump(cfg, open(path, "w"))
        cmd = [sys.executable, "-m", "bhole.prepare_tts", "--config", path]
        if FOREGROUND:
            subprocess.run(cmd, cwd=BASE_DIR, check=True)
        else:
            jobs.start(cmd, FEAT_DIR, f"prep_{s}")
    for s, _ in bounds:
        if not FOREGROUND:
            jobs.wait(FEAT_DIR, f"prep_{s}", poll=60, quiet=True)
        print(jobs.status(FEAT_DIR, f"prep_{s}", lines=1)["tail"].strip())
    feats = []
    for s, _ in bounds:  # each shard wrote features.<start>.jsonl
        p = os.path.join(FEAT_DIR, f"features.{s}.jsonl")
        if not os.path.exists(p):
            raise SystemExit(f"shard {s} failed - its log:\n" + jobs.status(FEAT_DIR, f"prep_{s}", lines=30)["tail"])
        feats += data.read_jsonl(p)
    data.write_jsonl(os.path.join(FEAT_DIR, "features.jsonl"), feats)

feats = data.read_jsonl(os.path.join(FEAT_DIR, "features.jsonl"))
print(f"kept {len(feats)} of {n} utterances ({100 * len(feats) / n:.1f}%) after the alignment quality gate")

# 1% of utterances (same speakers, unseen recordings) for dev loss
is_dev = lambda r: int(hashlib.md5(r["feat"].encode()).hexdigest(), 16) % 100 == 0
data.write_jsonl(TTS["train_manifest"], [r for r in feats if not is_dev(r)])
data.write_jsonl(TTS["dev_manifest"], [r for r in feats if is_dev(r)])
data.write_jsonl(VOC["train_manifest"], [{"path": r["path"]} for r in rows])

# speaker list: minutes from the kept data + gender when the corpus provides it
speakers = json.load(open(TTS["speakers"]))
genders = corpora.speaker_genders(TTS_DATA)
minutes = {}
for r in feats:
    minutes[r["speaker"]] = minutes.get(r["speaker"], 0) + r["frames"] * 256 / 24000 / 60
for sp in speakers:
    sp["minutes"] = round(minutes.get(sp["name"], 0.0), 1)
    sp["gender"] = genders.get(sp["name"], "?")
json.dump(speakers, open(TTS["speakers"], "w"), indent=1)
print(f"{len(speakers)} speakers; dev {sum(map(is_dev, feats))} utts")
'''),
("code", r'''
# Cell 4 — train acoustic model AND vocoder at the same time (detached). Rerun to resume.
import torch
if torch.cuda.device_count() > 1:   # e.g. Kaggle T4 x2: one GPU each
    TTS["device"], VOC["device"] = "cuda:0", "cuda:1"
launch("bhole.train_tts", TTS, TTS_RUN)
launch("bhole.train_voc", VOC, VOC_RUN)
if KAGGLE:   # keep the session alive until both have saved this session's training
    from bhole import jobs; jobs.wait(TTS_RUN, "train"); jobs.wait(VOC_RUN, "train")
'''),
("code", r'''
# Cell 5 — progress (run any time)
show(TTS_RUN, keys=("mel", "dur", "pitch", "dev_loss"))
show(VOC_RUN, keys=("mel", "stft", "adv"))
# from bhole import jobs; jobs.wait(TTS_RUN, "train")
'''),
("code", r'''
# Cell 6 — pack bhole_tts.pt and synthesize sample voices
import torch, soundfile as sf
from IPython.display import Audio, display
from bhole.tts import load_tts, pack, speak

pack(TTS["out"], VOC["out"], TTS["speakers"], TTS_MODEL)
ac, voc, speakers = load_tts(TTS_MODEL, "cpu")
by_min = sorted(speakers, key=lambda s: -s["minutes"])
females = [s for s in by_min if s.get("gender") == "F"][:4]
males = [s for s in by_min if s.get("gender") == "M"][:4]
SAMPLE_VOICES = (females + males) or by_min[:8]
os.makedirs("samples", exist_ok=True)
text = "Hello! I am a tiny voice model, trained completely from scratch, and I run on a laptop processor."
for sp in SAMPLE_VOICES:
    wav = speak(ac, voc, text, sp["id"])
    path = f"samples/bhole_tts_spk{sp['id']}.wav"
    sf.write(path, wav.numpy(), 24000)
    print(f"speaker {sp['id']} ({sp['name']}, {sp.get('gender', '?')}, {sp['minutes']} min of data)")
    display(Audio(path))
# terminal:  python -m bhole.cli tts --model bhole_tts.pt --text "Hi there" --speaker 12 --out hi.wav
'''),
("code", r'''
# Cell BENCH-EXT — round-trip intelligibility: TTS audio -> independent judge (Whisper-tiny) + our STT.
# Sentences come from LibriTTS-R test-clean (text never seen in training). tiny-voca is compared on the
# same sentences when train_scratch/inference.pt from tail-tts.ipynb exists.
import random, torch, torchaudio
from bhole import data
from bhole.stt import load_stt, transcribe, wer
from bhole.text import normalize
from bhole.tts import load_tts, speak
from transformers import AutoProcessor, WhisperForConditionalGeneration

device = "cuda" if torch.cuda.is_available() else "cpu"
sentences = [r["text"] for r in random.Random(0).sample(data.read_jsonl(TEST_ROWS), 60) if 3 <= len(r["text"].split()) <= 25][:40]
proc = AutoProcessor.from_pretrained("openai/whisper-tiny")
judge = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(device).eval()
our_stt, our_fe = load_stt(STT_MODEL, device)

def whisper(wavs16):
    inp = proc([w.numpy() for w in wavs16], sampling_rate=16000, return_tensors="pt").input_features.to(device)
    with torch.no_grad():
        out = judge.generate(inp, language="en", task="transcribe")
    return proc.batch_decode(out, skip_special_tokens=True)

def score(name, wavs24):
    w16 = [torchaudio.functional.resample(w, 24000, 16000) for w in wavs24]
    refs = [proc.tokenizer.normalize(s) for s in sentences]
    j = [proc.tokenizer.normalize(h) for h in whisper(w16)]
    o = [transcribe(our_stt, our_fe, w, device) for w in w16]
    res = {"WER% judged by Whisper-tiny": round(100 * wer(refs, j), 2),
           "WER% judged by Bhole-STT": round(100 * wer([normalize(s) for s in sentences], o), 2)}
    print(name, res, flush=True)
    return res

ac, voc, speakers = load_tts(TTS_MODEL, "cpu")
results = {}
for sp in SAMPLE_VOICES[:4]:
    results[f"Bhole-TTS speaker {sp['id']}"] = score(f"speaker {sp['id']}", [speak(ac, voc, s, sp["id"]) for s in sentences])

tv = os.path.join(BASE_DIR, "train_scratch", "inference.pt")
if os.path.exists(tv):
    env = {**os.environ, "TINY_VOCA_FRONTEND": "own",
           "DIZIONE_DATA": os.path.join(BASE_DIR, "weights", "phonemizer", "built")}
    wavs = []
    for i, s in enumerate(sentences):
        out = os.path.join(BASE_DIR, "samples", f"tinyvoca_{i}.wav")
        subprocess.run([sys.executable, "-m", "tiny_voca.infer", "--checkpoint", tv, "--voice", "F2", "--text", s,
                        "--output", out], check=True, env=env, capture_output=True)
        from bhole.audio import load
        wavs.append(load(out, 24000))
    results["tiny-voca F2 (tail-tts)"] = score("tiny-voca", wavs)
json.dump(results, open(os.path.join(BASE_DIR, "benchmark_bhole_tts_roundtrip.json"), "w"), indent=1)
'''),
("code", r'''
# Cell 8 — size and CPU speed
import time, torch
from bhole.tts import load_tts, speak

torch.set_num_threads(4)   # laptop-like; os.cpu_count() on a shared server oversubscribes and skews timing
ac, voc, speakers = load_tts(TTS_MODEL, "cpu")
report = {
    "acoustic_params_M": round(sum(p.numel() for p in ac.parameters()) / 1e6, 2),
    "vocoder_params_M": round(sum(p.numel() for p in voc.parameters()) / 1e6, 2),
    "file_MB": round(os.path.getsize(TTS_MODEL) / 1e6, 2),
    "speakers": len(speakers),
}
lines = ["Hello.", "The quick brown fox jumps over the lazy dog.",
         "Scientists at the laboratory discovered a new method for synthesizing human speech."]
speak(ac, voc, lines[0], 0)  # warm-up
for s in lines:
    t = time.perf_counter(); wav = speak(ac, voc, s, 0); dt = time.perf_counter() - t
    report[f"CPU RTF ({len(s)} chars)"] = round(dt / (wav.numel() / 24000), 4)
try:
    import resource
    report["peak_RAM_MB"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
except ImportError:
    pass
print(json.dumps(report, indent=1))
json.dump(report, open(os.path.join(BASE_DIR, "benchmark_bhole_tts.json"), "w"), indent=1)
'''),
("code", r'''
# Cell CLEAN — delete the downloaded audio once training is done (models, features, results are kept)
from bhole import jobs
if os.path.exists(TTS_MODEL) and not any(jobs.status(d, "train")["running"] for d in (TTS_RUN, VOC_RUN)):
    for p in glob.glob(os.path.join(DATA_DIR, "*")):
        if not p.endswith(".jsonl"):
            (os.unlink if os.path.islink(p) or os.path.isfile(p) else shutil.rmtree)(p)
            print("deleted", p)
else:
    print("training not finished - keeping the data")
'''),
]

notebook(stt_cells, os.path.join(OUT, "bhole-stt.ipynb"))
notebook(tts_cells, os.path.join(OUT, "bhole-tts.ipynb"))
