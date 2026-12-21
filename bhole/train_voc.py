"""Train the Bhole-Voc vocoder.   python -m bhole.train_voc --config voc.json

Config keys: run_dir, train_manifest (rows {path} of 24 kHz-capable audio), out,
model{d,n,heads,window,loops}, init (fp16 vocoder file to start the generator from),
mpd_ch, mrd_ch (discriminator widths: training only, no inference cost), steps, max_seconds, batch_size, segment, lr, gan_start,
w_mel, w_stft, w_fm, log_every, save_every, num_workers, seed, device.
Loss: w_mel*mel L1 + w_stft*multi-res STFT (+ adversarial + w_fm*feature matching after gan_start).
Source-filter generators (model.sf) also get w_f0*L1 log-F0 on voiced frames + w_v*voicing BCE against
audio.pitch of the real segment, and are driven by that real F0 with probability tf_p (else their own).
init_partial: load only the init tensors whose shapes match (e.g. a plain vocoder's trunk into an sf one).
"""
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .audio import TTSMel, pitch
from .data import VocDataset, read_jsonl
from .trainutil import Checkpointer, MetricsLog, cosine_lr, device_and_amp, load_config, save_fp16
from .vocoder import (MultiPeriodDisc, MultiResDisc, BholeVoc, disc_loss, feat_match_loss,
                      gen_adv_loss, mrstft_loss)

DEFAULTS = {
    "model": {}, "steps": 400_000, "max_seconds": 12 * 3600, "batch_size": 32, "segment": 8192,
    "lr": 2e-4, "gan_start": 20_000, "w_mel": 45.0, "w_stft": 2.0, "w_fm": 2.0, "log_every": 200,
    "save_every": 2000, "num_workers": 8, "seed": 20261122, "device": None, "fit_to_budget": False, "calib_steps": 300,
    "init": None, "mpd_ch": [16, 64, 256, 256], "mrd_ch": 32,
    "w_f0": 10.0, "w_v": 1.0, "tf_p": 0.5,
}


def main(cfg=None):
    cfg = load_config(cfg, DEFAULTS)
    # max_seconds = total budget the step count is fitted to; session_seconds = stop+save for this run (Kaggle 12 h cap)
    session = cfg.get("session_seconds") or cfg["max_seconds"]
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device, amp_dtype, use_amp = device_and_amp(cfg)
    rows = read_jsonl(cfg["train_manifest"])
    print(f"train {len(rows)} files | device {device}", flush=True)

    G = BholeVoc(**cfg["model"]).to(device)
    if cfg["init"]:
        ck0 = torch.load(cfg["init"], map_location="cpu", weights_only=True)
        sd0, own = {k: v.float() for k, v in ck0["model"].items()}, G.state_dict()
        if cfg.get("init_partial"):
            sd0 = {k: v for k, v in sd0.items() if k in own and own[k].shape == v.shape}
            print(f"partial init: {len(sd0)}/{len(own)} tensors", flush=True)
        G.load_state_dict(sd0, strict=not cfg.get("init_partial"))
        print(f"generator initialised from {cfg['init']}", flush=True)
    mpd = MultiPeriodDisc(ch=cfg["mpd_ch"]).to(device)
    mrd = MultiResDisc(ch=cfg["mrd_ch"]).to(device)
    if cfg.get("init_disc"):  # discriminators from an earlier run's last.pt (same widths)
        st = torch.load(cfg["init_disc"], map_location="cpu", weights_only=False)
        mpd.load_state_dict(st["mpd"]); mrd.load_state_dict(st["mrd"])
        print(f"discriminators initialised from {cfg['init_disc']}", flush=True)
    mel_fn = TTSMel().to(device)
    print(f"generator params {sum(p.numel() for p in G.parameters()) / 1e6:.2f}M", flush=True)
    opt_g = torch.optim.AdamW(G.parameters(), lr=cfg["lr"], betas=(0.8, 0.99))
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=cfg["lr"], betas=(0.8, 0.99))
    lr_f = lambda s: cosine_lr(s, 0, cfg["steps"], floor=0.1)
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lr_f)
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_f)

    ck, log = Checkpointer(cfg["run_dir"], keep=2), MetricsLog(os.path.join(cfg["run_dir"], "metrics.jsonl"))
    step = 0
    state = ck.load()
    if state:
        G.load_state_dict(state["model"]); mpd.load_state_dict(state["mpd"]); mrd.load_state_dict(state["mrd"])
        opt_g.load_state_dict(state["opt_g"]); opt_d.load_state_dict(state["opt_d"])
        sch_g.load_state_dict(state["sch_g"]); sch_d.load_state_dict(state["sch_d"])
        step = state["step"]
        if cfg["fit_to_budget"]:
            cfg["steps"] = state["config"]["steps"]
        print(f"resumed at step {step} of {cfg['steps']}", flush=True)
    start_step = step

    def save():
        ck.save(step, model=G.state_dict(), mpd=mpd.state_dict(), mrd=mrd.state_dict(),
                opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(), sch_g=sch_g.state_dict(),
                sch_d=sch_d.state_dict(), config=cfg)

    ac = lambda: torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp)
    t0 = t_log = t_gan = time.time()
    sums, n_log = {}, 0
    while step < cfg["steps"] and time.time() - t0 < session:
        dl = DataLoader(VocDataset(rows, cfg["segment"]), batch_size=cfg["batch_size"], shuffle=True,
                        drop_last=len(rows) >= cfg["batch_size"], num_workers=cfg["num_workers"],
                        pin_memory=device != "cpu")
        for y in dl:
            if isinstance(y, (list, tuple)):  # (wave, input mel): teacher-forced acoustic-model mels
                y, mel_in = y[0].to(device, non_blocking=True), y[1].to(device, non_blocking=True)
                mel = mel_fn(y).transpose(1, 2)
            else:
                y = y.to(device, non_blocking=True)
                mel = mel_in = mel_fn(y).transpose(1, 2)
            parts = {}
            if G.sf:
                with torch.no_grad():
                    f0_t = pitch(y)[:, : mel_in.shape[1]]
                with ac():
                    y_hat, lf0_hat, v_logit = G(mel_in, f0=f0_t if random.random() < cfg["tf_p"] else None, aux=True)
                vt = (f0_t > 0).float()
                f0_l = ((lf0_hat - f0_t).abs() * vt).sum() / vt.sum().clamp(min=1)
                v_l = F.binary_cross_entropy_with_logits(v_logit, vt)
                parts.update(f0=f0_l.item(), v=v_l.item())
            else:
                with ac():
                    y_hat = G(mel_in)
            y_hat = y_hat.float()
            gan = step >= cfg["gan_start"]

            if gan:  # discriminator step
                with ac():
                    lr_p, _ = mpd(y); lf_p, _ = mpd(y_hat.detach())
                    lr_r, _ = mrd(y); lf_r, _ = mrd(y_hat.detach())
                d_loss = disc_loss([x.float() for x in lr_p], [x.float() for x in lf_p]) + \
                         disc_loss([x.float() for x in lr_r], [x.float() for x in lf_r])
                opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
                parts["disc"] = d_loss.item()

            mel_l = F.l1_loss(mel_fn(y_hat).transpose(1, 2), mel)
            stft_l = mrstft_loss(y_hat, y)
            g_loss = cfg["w_mel"] * mel_l + cfg["w_stft"] * stft_l
            if G.sf:
                g_loss = g_loss + cfg["w_f0"] * f0_l + cfg["w_v"] * v_l
            parts.update(mel=mel_l.item(), stft=stft_l.item())
            if gan:
                with ac():
                    lr_p, fr_p = mpd(y); lf_p, ff_p = mpd(y_hat)
                    lr_r, fr_r = mrd(y); lf_r, ff_r = mrd(y_hat)
                adv = gen_adv_loss([x.float() for x in lf_p]) + gen_adv_loss([x.float() for x in lf_r])
                fm = feat_match_loss(fr_p, ff_p) + feat_match_loss(fr_r, ff_r)
                g_loss = g_loss + adv + cfg["w_fm"] * fm
                parts.update(adv=adv.item(), fm=fm.item())
            opt_g.zero_grad(set_to_none=True)
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 100.0)
            opt_g.step(); sch_g.step()
            if gan:
                sch_d.step()
            step += 1
            if step == cfg["gan_start"]:
                t_gan = time.time()
            # GAN steps are much slower, so measure speed only once the GAN is running
            if cfg["fit_to_budget"] and start_step <= cfg["gan_start"] and step == cfg["gan_start"] + cfg["calib_steps"]:
                now = time.time()
                speed = cfg["calib_steps"] / max(now - t_gan, 1e-9)
                remaining = cfg["max_seconds"] - (now - t0)
                cfg["steps"] = min(cfg["steps"], step + int(speed * remaining * 0.97))
                cfg["fitted_at"] = step
                print(f"measured GAN speed -> training for {cfg['steps']} steps to fit the time budget", flush=True)
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n_log += 1

            if step % cfg["log_every"] == 0:
                now = time.time()
                rec = {"step": step, **{k: v / n_log for k, v in sums.items()}, "lr": sch_g.get_last_lr()[0],
                       "steps_per_s": cfg["log_every"] / (now - t_log), "elapsed_h": (now - t0) / 3600}
                print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
                log.write(rec); sums, n_log, t_log = {}, 0, now
            if step % cfg["save_every"] == 0:
                save()
            if step >= cfg["steps"] or time.time() - t0 >= session:
                break

    save()
    save_fp16(cfg["out"], "bhole-voc", G.config, G.state_dict())
    print(f"saved -> {cfg['out']} (step {step})", flush=True)
    return {"start_step": start_step, "step": step}


if __name__ == "__main__":
    main()
