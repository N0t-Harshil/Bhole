"""Run bhole-stt.ipynb on this PC without Jupyter, in growing-data stages: train on 100 h while the next
subset downloads in the background, then continue (fresh LR cycle) on more data. Afterwards: evaluate,
build + tune the word LM, delete the downloaded audio.        python tools/run_local.py
Rerun the same command after a reboot: finished stages are skipped and training resumes."""
import json
import os
import sys
import threading

# (training subsets, CPU days). Each stage starts from the previous stage's model.
STAGES = [
    (["train-clean-100"], 1.5),
    (["train-clean-100", "train-clean-360"], 4.5),
]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # Windows log files default to cp1252, which can't print the cell titles
cells = {}
g = {"__name__": "__main__", "display": print}


def load(notebook="bhole-stt.ipynb"):
    """Read a notebook's code cells into `cells`, keyed by their '# Cell N' title (shell '!' lines dropped)."""
    cells.clear()
    for c in json.load(open(os.path.join(ROOT, "legacy", notebook), encoding="utf-8"))["cells"]:
        src = "".join(c["source"]).lstrip()
        if c["cell_type"] == "code":
            cells[src.split("—")[0].strip()] = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("!"))


load()


def run(name):
    print(f"\n===== {cells[name].splitlines()[0]}", flush=True)
    exec(compile(cells[name], name, "exec"), g)


def download(subsets):
    from pathlib import Path
    from bhole import corpora
    for sub in subsets:
        corpora.get_openslr(12, [f"{sub}.tar.gz"], g["DATA_DIR"], Path(g["DATA_DIR"]) / "LibriSpeech" / sub,
                            marker="*/*/*.trans.txt")


def main():
    os.chdir(ROOT)
    # workers for evaluation re-import this file on Windows (spawn), so nothing may run at import time
    run("# Cell 0")
    STT, final_out = g["STT"], g["STT"]["out"]
    prev_out, fetch = None, None
    for i, (subsets, days) in enumerate(STAGES):
        last = i == len(STAGES) - 1
        out = final_out if last else os.path.join(ROOT, f"bhole_stt_s{i + 1}.pt")
        run_dir = os.path.join(ROOT, "runs", f"bhole_stt_s{i + 1}")
        g["TRAIN_SETS"], g["RUN_DIR"] = subsets, run_dir
        STT.update(run_dir=run_dir, out=out, max_seconds=days * 86400,
                   train_manifest=os.path.join(g["DATA_DIR"], f"bhole_stt_train_s{i + 1}.jsonl"))
        if prev_out:  # continue from the previous stage with a gentler fresh LR cycle
            STT.update(init=prev_out, lr=6e-4, warmup=2000)
        prev_out = out
        if os.path.exists(out):
            print(f"stage {i + 1} already done ({out})", flush=True)
            continue
        if fetch:
            fetch.join()
        run("# Cell 1"); run("# Cell 2")
        if i == 0:
            run("# Cell 3")
        if not last:  # fetch the next stage's new subsets while this stage trains
            new = [s for s in STAGES[i + 1][0] if s not in subsets]
            fetch = threading.Thread(target=download, args=(new,), daemon=True)
            fetch.start()
        run("# Cell 4")
        from bhole import jobs
        jobs.wait(run_dir, "train", poll=300, quiet=True)
        print(jobs.status(run_dir, "train", lines=3)["tail"], flush=True)
        if not os.path.exists(out):
            sys.exit(f"stage {i + 1} stopped without a model - see {run_dir}/train.log")

    for name in ("# Cell 6", "# Cell 9", "# Cell 10", "# Cell 11", "# Cell CLEAN"):
        run(name)
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
