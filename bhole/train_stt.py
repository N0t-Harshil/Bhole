"""Train Bhole-STT.   python -m bhole.train_stt --config stt.json

Config keys (defaults below): run_dir, train_manifest, dev_manifest, out, model{d,n,heads,window,dropout},
steps, max_seconds (wall budget per run), batch_seconds, max_batch, max_utt_seconds, lr, warmup,
weight_decay, grad_clip, speed_perturb, log_every, eval_every, save_every, dev_subset, average_last,
num_workers, seed, device.  Rerunning with the same run_dir resumes from last.pt.
"""
import os
import random
import time

import torch
import torchaudio
from torch.utils.data import DataLoader

from .audio import STTMel
from .data import STTDataset, bucket_batches, read_jsonl, stt_collate
from .stt import BholeSTT, evaluate, save_inference
from .text import normalize
from .trainutil import Checkpointer, MetricsLog, cosine_lr, device_and_amp, fit_steps, load_config

DEFAULTS = {
    "model": {}, "steps": 150_000, "max_seconds": 34 * 3600, "batch_seconds": 1200, "max_batch": 128,
    "max_utt_seconds": 20.0, "lr": 1.5e-3, "warmup": 5000, "weight_decay": 1e-3, "grad_clip": 5.0,
    "speed_perturb": True, "log_every": 100, "eval_every": 5000, "save_every": 1000, "dev_subset": 500,
    "average_last": 5, "num_workers": 8, "seed": 20261122, "device": None, "fit_to_budget": False, "calib_steps": 300,
}


def usable(r, max_s):
    n = len(normalize(r["text"]))
    # CTC needs at least one output frame (40 ms, 25/s) per character, with margin for speed-up
    return 0 < n <= r["duration"] * 25 * 0.85 and 0.3 <= r["duration"] <= max_s


def main(cfg=None):
    cfg = load_config(cfg, DEFAULTS)
    # max_seconds = total budget the step count is fitted to; session_seconds = stop+save for this run (Kaggle 12 h cap)
    session = cfg.get("session_seconds") or cfg["max_seconds"]
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device, amp_dtype, use_amp = device_and_amp(cfg)
    rows = [r for r in read_jsonl(cfg["train_manifest"]) if usable(r, cfg["max_utt_seconds"])]
    dev = read_jsonl(cfg["dev_manifest"])
    dev = random.Random(0).sample(dev, min(cfg["dev_subset"], len(dev)))
    durs = [r["duration"] for r in rows]
    print(f"train {len(rows)} utts / {sum(durs) / 3600:.1f} h | dev subset {len(dev)} | device {device}", flush=True)

    model = BholeSTT(**cfg["model"]).to(device)
    fe = STTMel().to(device)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    fmask = torchaudio.transforms.FrequencyMasking(27, iid_masks=True)
    tmask = torchaudio.transforms.TimeMasking(40, iid_masks=True, p=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: cosine_lr(s, cfg["warmup"], cfg["steps"]))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)

    ck, log = Checkpointer(cfg["run_dir"], keep=cfg["average_last"]), MetricsLog(os.path.join(cfg["run_dir"], "metrics.jsonl"))
    step, epoch, best = 0, 0, float("inf")
    state = ck.load()
    if state:
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"]); scaler.load_state_dict(state["scaler"])
        step, epoch, best = state["step"], state["epoch"], state["best"]
        if cfg["fit_to_budget"]:
            cfg["steps"] = state["config"]["steps"]
        print(f"resumed at step {step} of {cfg['steps']}", flush=True)
    elif cfg.get("init"):  # continue training from a finished model (fresh optimizer + LR schedule)
        ck0 = torch.load(cfg["init"], map_location="cpu", weights_only=True)
        # a looped model may start from an unlooped one; with init_partial also a shallower one (its first n blocks)
        skip = {"loops", "n"} if cfg.get("init_partial") else {"loops"}
        same = lambda c: {k: v for k, v in c.items() if k not in skip}
        if same(ck0["config"]) != same(model.config):
            raise ValueError(f"init model config {ck0['config']} != this run's model config {model.config}")
        sd, own = {k: v.float() if v.is_floating_point() else v for k, v in ck0["model"].items()}, model.state_dict()
        if cfg.get("init_partial"):
            sd = {k: v for k, v in sd.items() if k in own}
        model.load_state_dict(sd, strict=not cfg.get("init_partial"))
        print(f"initialised {len(sd)}/{len(own)} tensors from {cfg['init']}", flush=True)
    start_step = step

    def save():
        ck.save(step, model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                scaler=scaler.state_dict(), epoch=epoch, best=best, config=cfg)

    t0 = t_log = time.time()
    loss_sum = loss_n = 0
    model.train()
    while step < cfg["steps"] and time.time() - t0 < session:
        batches = bucket_batches(durs, cfg["batch_seconds"], cfg["max_batch"], seed=cfg["seed"] + epoch)
        dl = DataLoader(STTDataset(rows, speed_perturb=cfg["speed_perturb"]), batch_sampler=batches,
                        collate_fn=stt_collate, num_workers=cfg["num_workers"], pin_memory=device != "cpu")
        for wav, wl, tgt, tl in dl:
            wav, wl, tgt, tl = wav.to(device, non_blocking=True), wl.to(device), tgt.to(device), tl.to(device)
            with torch.no_grad():
                feat, fl = fe(wav, wl)
                f4 = feat.unsqueeze(1)
                for _ in range(2):
                    f4 = fmask(f4)
                for _ in range(10):
                    f4 = tmask(f4)
                feat = f4.squeeze(1)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp):
                logits, ol = model(feat, fl)
            loss = ctc(logits.float().log_softmax(-1).transpose(0, 1), tgt, ol, tl)
            if not torch.isfinite(loss):
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if cfg["fit_to_budget"] and start_step == 0 and step == cfg["calib_steps"]:
                cfg["steps"] = fit_steps(cfg["steps"], step, time.time() - t0, cfg["max_seconds"])
                print(f"measured speed -> training for {cfg['steps']} steps to fit the time budget", flush=True)
            loss_sum += loss.item(); loss_n += 1

            if step % cfg["log_every"] == 0:
                now = time.time()
                rec = {"step": step, "epoch": epoch, "loss": loss_sum / loss_n, "grad_norm": float(gnorm),
                       "lr": sched.get_last_lr()[0], "steps_per_s": cfg["log_every"] / (now - t_log),
                       "elapsed_h": (now - t0) / 3600}
                print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
                log.write(rec); loss_sum = loss_n = 0; t_log = now
            if step % cfg["eval_every"] == 0:
                ev = evaluate(model, fe, dev, device, num_workers=min(2, cfg["num_workers"]),
                              amp_dtype=amp_dtype if use_amp else None)
                print(f"  dev WER {ev['wer']:.4f} CER {ev['cer']:.4f}", flush=True)
                for _, r, h in ev["pairs"][:2]:
                    print(f"    REF {r}\n    HYP {h}", flush=True)
                log.write({"step": step, "dev_wer": ev["wer"], "dev_cer": ev["cer"]})
                if ev["wer"] < best:
                    best = ev["wer"]
                    save_inference(model, os.path.join(cfg["run_dir"], "best.pt"))
            if step % cfg["save_every"] == 0:
                save()
            if step >= cfg["steps"] or time.time() - t0 >= session:
                break
        else:
            epoch += 1

    save()
    save_inference(model, cfg["out"], state_dict=ck.average_last(cfg["average_last"]))
    note = "finished" if step >= cfg["steps"] else "time budget reached (rerun to continue)"
    print(f"{note} at step {step}: averaged last {cfg['average_last']} checkpoints -> {cfg['out']}", flush=True)
    return {"start_step": start_step, "step": step}


if __name__ == "__main__":
    main()
