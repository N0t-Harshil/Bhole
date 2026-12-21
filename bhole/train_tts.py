"""Train the Bhole-TTS acoustic model.   python -m bhole.train_tts --config tts.json

Config keys: run_dir, train_manifest / dev_manifest (features.jsonl rows from prepare_tts), speakers
(speakers.json), out, init / init_speakers (warm start, keeping only those old speaker rows), model{d,enc,dec,spk_dim,heads,window,dropout}, steps, max_seconds,
batch_frames (padded mel frames per batch), max_batch, lr, warmup, weight_decay, grad_clip,
log_every, eval_every, save_every, dev_subset, average_last, num_workers, seed, device.
"""
import json
import os
import random
import time

import torch
from torch.utils.data import DataLoader

from .data import TTSDataset, bucket_batches, read_jsonl, tts_collate
from .trainutil import Checkpointer, MetricsLog, cosine_lr, device_and_amp, fit_steps, load_config, save_fp16
from .tts import BholeTTS, tts_loss

DEFAULTS = {
    "model": {}, "steps": 120_000, "max_seconds": 12 * 3600, "batch_frames": 40_000, "max_batch": 64,
    "lr": 1e-3, "warmup": 4000, "weight_decay": 1e-2, "grad_clip": 1.0, "log_every": 100,
    "eval_every": 5000, "save_every": 1000, "dev_subset": 300, "average_last": 5, "num_workers": 8,
    "seed": 20261122, "device": None, "max_frames": 1500, "fit_to_budget": False, "calib_steps": 300,
}


def _to(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def dev_loss(model, rows, device, amp_dtype, use_amp, batch_frames):
    model.eval()
    batches = bucket_batches([r["frames"] for r in rows], batch_frames, 64, shuffle=False)
    tot, n = 0.0, 0
    for b in DataLoader(TTSDataset(rows), batch_sampler=batches, collate_fn=tts_collate):
        b = _to(b, device)
        with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
            out = model(b["ids"], b["ids_lens"], b["spk"], b["dur"], b["pitch"])
        out = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in out.items()}
        tot += tts_loss(out, b)[0].item() * len(b["spk"]); n += len(b["spk"])
    model.train()
    return tot / max(1, n)


def main(cfg=None):
    cfg = load_config(cfg, DEFAULTS)
    # max_seconds = total budget the step count is fitted to; session_seconds = stop+save for this run (Kaggle 12 h cap)
    session = cfg.get("session_seconds") or cfg["max_seconds"]
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device, amp_dtype, use_amp = device_and_amp(cfg)
    rows = [r for r in read_jsonl(cfg["train_manifest"]) if r["frames"] <= cfg["max_frames"]]
    dev = read_jsonl(cfg["dev_manifest"])
    dev = random.Random(0).sample(dev, min(cfg["dev_subset"], len(dev)))
    with open(cfg["speakers"], encoding="utf-8") as f:
        speakers = json.load(f)
    frames = [r["frames"] for r in rows]
    print(f"train {len(rows)} utts | {len(speakers)} speakers | dev {len(dev)} | device {device}", flush=True)
    if not dev:
        print("warning: dev manifest is empty - dev loss will not be computed", flush=True)

    model = BholeTTS(len(speakers), **cfg["model"]).to(device)
    if cfg.get("init"):  # warm start from an acoustic file; init_speakers = the old speaker ids to keep, in order
        sd = {k: v.float() if v.is_floating_point() else v
              for k, v in torch.load(cfg["init"], map_location="cpu", weights_only=True)["model"].items()}
        if cfg.get("init_speakers") is not None:
            sd["speakers.weight"] = sd["speakers.weight"][torch.tensor(cfg["init_speakers"])]
        model.load_state_dict(sd)
        print(f"initialised from {cfg['init']}", flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, cfg["warmup"], cfg["steps"]))
    ck, log = Checkpointer(cfg["run_dir"], keep=cfg["average_last"]), MetricsLog(os.path.join(cfg["run_dir"], "metrics.jsonl"))
    step, epoch, best = 0, 0, float("inf")
    state = ck.load()
    if state:
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); sched.load_state_dict(state["sched"])
        step, epoch, best = state["step"], state["epoch"], state["best"]
        if cfg["fit_to_budget"]:
            cfg["steps"] = state["config"]["steps"]
        print(f"resumed at step {step} of {cfg['steps']}", flush=True)
    start_step = step

    def save():
        ck.save(step, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                epoch=epoch, best=best, config=cfg)

    t0 = t_log = time.time()
    sums, n_log = {}, 0
    model.train()
    while step < cfg["steps"] and time.time() - t0 < session:
        batches = bucket_batches(frames, cfg["batch_frames"], cfg["max_batch"], seed=cfg["seed"] + epoch)
        dl = DataLoader(TTSDataset(rows), batch_sampler=batches, collate_fn=tts_collate,
                        num_workers=cfg["num_workers"], pin_memory=device != "cpu")
        for b in dl:
            b = _to(b, device)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                out = model(b["ids"], b["ids_lens"], b["spk"], b["dur"], b["pitch"])
            out = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in out.items()}
            loss, parts = tts_loss(out, b)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if cfg["fit_to_budget"] and start_step == 0 and step == cfg["calib_steps"]:
                cfg["steps"] = fit_steps(cfg["steps"], step, time.time() - t0, cfg["max_seconds"])
                print(f"measured speed -> training for {cfg['steps']} steps to fit the time budget", flush=True)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n_log += 1

            if step % cfg["log_every"] == 0:
                now = time.time()
                rec = {"step": step, "epoch": epoch, **{k: v / n_log for k, v in sums.items()},
                       "grad_norm": float(gnorm), "lr": sched.get_last_lr()[0],
                       "steps_per_s": cfg["log_every"] / (now - t_log), "elapsed_h": (now - t0) / 3600}
                print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
                log.write(rec); sums, n_log, t_log = {}, 0, now
            if step % cfg["eval_every"] == 0 and dev:
                dl_ = dev_loss(model, dev, device, amp_dtype, use_amp, cfg["batch_frames"])
                print(f"  dev loss {dl_:.4f}", flush=True)
                log.write({"step": step, "dev_loss": dl_})
                best = min(best, dl_)
            if step % cfg["save_every"] == 0:
                save()
            if step >= cfg["steps"] or time.time() - t0 >= session:
                break
        else:
            epoch += 1

    save()
    save_fp16(cfg["out"], "bhole-tts-acoustic", model.config, ck.average_last(cfg["average_last"]))
    note = "finished" if step >= cfg["steps"] else "time budget reached (rerun to continue)"
    print(f"{note} at step {step} -> {cfg['out']}", flush=True)
    return {"start_step": start_step, "step": step}


if __name__ == "__main__":
    main()
