"""Train the one-model BholeTTS (text -> waveform, built-in source-filter head) end to end.
    python -m bhole.train_e2e --config e2e.json

Each step: whole utterances through encoder/decoder with ground-truth durations and pitch (mel L1 +
duration + pitch losses as before), then a random window of segment//hop + 1 decoder frames per utterance
goes through the head and is compared with the matching real audio: w_mel*mel L1 + w_stft*multi-res STFT
+ w_f0*log-F0 L1 (voiced) + w_v*voicing BCE, and after gan_start adversarial + w_fm*feature matching.
The head's source runs on the real F0 with probability tf_p, else on its own prediction.

Config keys: run_dir, out, train_manifest (TTS feature rows + "path" to the 24 kHz audio), speakers, model,
init (acoustic file to start from; tensors whose names/shapes match), init_disc (a vocoder run's last.pt),
mpd_ch, mrd_ch, steps, max_seconds, batch_frames, max_batch, segment, lr, warmup, grad_clip, gan_start,
w_mel, w_stft, w_f0, w_v, w_fm, w_tts, tf_p, log_every, save_every, num_workers, seed, device.
"""
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .audio import TTS_HOP, TTS_SR, TTSMel, load, pitch
from .data import TTSDataset, bucket_batches, read_jsonl, tts_collate
from .trainutil import Checkpointer, MetricsLog, cosine_lr, device_and_amp, load_config, save_fp16
from .tts import BholeTTS, tts_loss
from .vocoder import MultiPeriodDisc, MultiResDisc, disc_loss, feat_match_loss, gen_adv_loss, mrstft_loss

DEFAULTS = {
    "model": {}, "steps": 40_000, "max_seconds": 8 * 3600, "batch_frames": 12_000, "max_batch": 16,
    "segment": 16384, "lr": 2e-4, "warmup": 1000, "grad_clip": 5.0, "gan_start": 3000,
    "w_mel": 45.0, "w_stft": 2.0, "w_f0": 10.0, "w_v": 1.0, "w_fm": 2.0, "w_tts": 1.0, "tf_p": 0.5,
    "mpd_ch": [16, 64, 256, 256], "mrd_ch": 32, "log_every": 100, "save_every": 1000, "num_workers": 4,
    "seed": 20261213, "device": None, "max_frames": 1500,
}


class E2EDataset(Dataset):
    """TTS features plus the utterance's 24 kHz audio."""

    def __init__(self, rows):
        self.rows, self.feats = rows, TTSDataset(rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        d = self.feats[i]
        d["wav"] = load(self.rows[i]["path"], TTS_SR)
        return d


def e2e_collate(batch):
    out = tts_collate(batch)
    out["wavs"] = [b["wav"] for b in batch]
    return out


def windows(hidden, mel_lens, wavs, n, hop):
    """Random n+1-frame window of decoder frames per utterance and its n*hop samples of real audio."""
    hs, ys = [], []
    for b, w in enumerate(wavs):
        T = int(min(mel_lens[b].item(), w.numel() // hop + 1))
        f = random.randint(0, max(0, T - n - 1))
        h = hidden[b, f: f + n + 1]
        if h.shape[0] < n + 1:
            h = F.pad(h, (0, 0, 0, n + 1 - h.shape[0]))
        y = w[f * hop: f * hop + n * hop]
        hs.append(h); ys.append(F.pad(y, (0, n * hop - y.numel())))
    return torch.stack(hs), torch.stack(ys)


def main(cfg=None):
    cfg = load_config(cfg, DEFAULTS)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device, amp_dtype, use_amp = device_and_amp(cfg)
    n = cfg["segment"] // TTS_HOP
    rows = [r for r in read_jsonl(cfg["train_manifest"]) if n + 2 <= r["frames"] <= cfg["max_frames"]]
    with open(cfg["speakers"], encoding="utf-8") as f:
        speakers = json.load(f)
    print(f"train {len(rows)} utts | {len(speakers)} speakers | device {device}", flush=True)

    model = BholeTTS(len(speakers), **cfg["model"]).to(device)
    if cfg.get("init"):
        own = model.state_dict()
        sd = {k: v.float() if v.is_floating_point() else v
              for k, v in torch.load(cfg["init"], map_location="cpu", weights_only=True)["model"].items()}
        sd = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
        model.load_state_dict(sd, strict=False)
        print(f"initialised {len(sd)}/{len(own)} tensors from {cfg['init']}", flush=True)
    mpd, mrd = MultiPeriodDisc(ch=cfg["mpd_ch"]).to(device), MultiResDisc(ch=cfg["mrd_ch"]).to(device)
    if cfg.get("init_disc"):
        st = torch.load(cfg["init_disc"], map_location="cpu", weights_only=False)
        mpd.load_state_dict(st["mpd"]); mrd.load_state_dict(st["mrd"])
        print(f"discriminators initialised from {cfg['init_disc']}", flush=True)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"params {n_all / 1e6:.2f}M (head {sum(p.numel() for p in model.head.parameters()) / 1e6:.2f}M)", flush=True)
    mel_fn = TTSMel().to(device)
    opt_g = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.8, 0.99), weight_decay=1e-2)
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=cfg["lr"], betas=(0.8, 0.99))
    sch_g = torch.optim.lr_scheduler.LambdaLR(opt_g, lambda s: cosine_lr(s, cfg["warmup"], cfg["steps"]))
    sch_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lambda s: cosine_lr(s, 0, cfg["steps"]))

    ck, log = Checkpointer(cfg["run_dir"], keep=3), MetricsLog(os.path.join(cfg["run_dir"], "metrics.jsonl"))
    step, epoch = 0, 0
    state = ck.load()
    if state:
        model.load_state_dict(state["model"]); mpd.load_state_dict(state["mpd"]); mrd.load_state_dict(state["mrd"])
        opt_g.load_state_dict(state["opt_g"]); opt_d.load_state_dict(state["opt_d"])
        sch_g.load_state_dict(state["sch_g"]); sch_d.load_state_dict(state["sch_d"])
        step, epoch = state["step"], state["epoch"]
        print(f"resumed at step {step} of {cfg['steps']}", flush=True)

    def save():
        ck.save(step, model=model.state_dict(), mpd=mpd.state_dict(), mrd=mrd.state_dict(), opt_g=opt_g.state_dict(),
                opt_d=opt_d.state_dict(), sch_g=sch_g.state_dict(), sch_d=sch_d.state_dict(), epoch=epoch, config=cfg)

    ac = lambda: torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp)
    fl = lambda xs: [x.float() for x in xs]
    t0 = t_log = time.time()
    sums, n_log = {}, 0
    model.train()
    while step < cfg["steps"] and time.time() - t0 < cfg["max_seconds"]:
        batches = bucket_batches([r["frames"] for r in rows], cfg["batch_frames"], cfg["max_batch"], seed=cfg["seed"] + epoch)
        dl = DataLoader(E2EDataset(rows), batch_sampler=batches, collate_fn=e2e_collate,
                        num_workers=cfg["num_workers"], persistent_workers=False)
        for b in dl:
            wavs = b.pop("wavs")
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with ac():
                out = model(b["ids"], b["ids_lens"], b["spk"], b["dur"], b["pitch"])
            tl, parts = tts_loss({k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
                                  for k, v in out.items()}, b)
            hwin, y = windows(out["hidden"], out["mel_lens"], wavs, n, TTS_HOP)
            y = y.to(device)
            with torch.no_grad():
                f0_t = pitch(y)[:, : n + 1]
            with ac():
                y_hat, lf0_hat, v_logit = model.wave_from_hidden(
                    hwin, out["c"], f0=f0_t if random.random() < cfg["tf_p"] else None, aux=True)
            y_hat = y_hat.float()
            gan = step >= cfg["gan_start"]
            if gan:
                with ac():
                    lr_p, _ = mpd(y); lf_p, _ = mpd(y_hat.detach()); lr_r, _ = mrd(y); lf_r, _ = mrd(y_hat.detach())
                d_loss = disc_loss(fl(lr_p), fl(lf_p)) + disc_loss(fl(lr_r), fl(lf_r))
                opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step(); sch_d.step()
                parts["disc"] = d_loss.item()
            vt = (f0_t > 0).float()
            f0_l = ((lf0_hat.float() - f0_t).abs() * vt).sum() / vt.sum().clamp(min=1)
            v_l = F.binary_cross_entropy_with_logits(v_logit.float(), vt)
            mel_l = F.l1_loss(mel_fn(y_hat), mel_fn(y))
            stft_l = mrstft_loss(y_hat, y)
            g = cfg["w_tts"] * tl + cfg["w_mel"] * mel_l + cfg["w_stft"] * stft_l + cfg["w_f0"] * f0_l + cfg["w_v"] * v_l
            parts.update(wmel=mel_l.item(), stft=stft_l.item(), f0=f0_l.item(), v=v_l.item())
            if gan:
                with ac():
                    lr_p, fr_p = mpd(y); lf_p, ff_p = mpd(y_hat); lr_r, fr_r = mrd(y); lf_r, ff_r = mrd(y_hat)
                adv = gen_adv_loss(fl(lf_p)) + gen_adv_loss(fl(lf_r))
                fm = feat_match_loss(fr_p, ff_p) + feat_match_loss(fr_r, ff_r)
                g = g + adv + cfg["w_fm"] * fm
                parts.update(adv=adv.item(), fm=fm.item())
            if not torch.isfinite(g):
                opt_g.zero_grad(set_to_none=True); continue
            opt_g.zero_grad(set_to_none=True); g.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt_g.step(); sch_g.step()
            step += 1
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n_log += 1
            if step % cfg["log_every"] == 0:
                now = time.time()
                rec = {"step": step, "epoch": epoch, **{k: v / n_log for k, v in sums.items()}, "grad_norm": float(gn),
                       "lr": sch_g.get_last_lr()[0], "steps_per_s": cfg["log_every"] / (now - t_log), "elapsed_h": (now - t0) / 3600}
                print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()), flush=True)
                log.write(rec); sums, n_log, t_log = {}, 0, now
            if step % cfg["save_every"] == 0:
                save()
            if step >= cfg["steps"] or time.time() - t0 >= cfg["max_seconds"]:
                break
        epoch += 1

    save()
    save_fp16(cfg["out"], "bhole-tts-acoustic", model.config, model.state_dict())
    print(f"saved -> {cfg['out']} (step {step})", flush=True)
    return {"step": step}


if __name__ == "__main__":
    main()
