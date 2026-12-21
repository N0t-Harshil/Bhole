"""Train BholeTTS2 (phonemes -> waveform, one model) on whole utterances.
    python -m bhole.train_tts2 --config tts2.json

Data rows (runs/kokoro_regen.py): {path, phonemes, dur (Kokoro 600-sample units incl. <bos>/<eos>), spk}.
Targets per frame are measured on the GPU from the audio: log-F0 and voicing (bhole.audio.pitch), energy.

Losses (weights after tiny-voca): duration 1 (MSE on log1p frames), pitch 2 (L1 log-F0, voiced), pitch spread 2,
voicing 1 (BCE), energy 1, auxiliary mel head 2, multi-resolution STFT 2, log-mel 10 on the whole waveform.
After gan_start: LSGAN adversarial + 30 x feature matching from multi-period and multi-resolution discriminators on
random crops, scaled every step so its gradient at the head's weights is gan_ratio x the reconstruction gradient
(capped at gan_scale_max). The decoder sees the recorded prosody for the first tf_hold steps, then a linear ramp
to tf_final by tf_hold + tf_ramp, so at the end it is trained on its own predictions as at inference.
Adaptive models (model.adaptive): each step runs a random number of loops drawn from depth_probs (index = loops-1),
so the model works at every depth and can exit early at inference. ema > 0 keeps an exponential moving average of
the weights; model_<step>.pt and the final file hold the averaged weights.
"""
import copy
import json
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .audio import TTS_HOP, TTS_SR, TTSMel, load, pitch
from .data import bucket_batches, read_jsonl
from .g2p import phone_ids
from .trainutil import Checkpointer, MetricsLog, device_and_amp, load_config, save_fp16
from .tts2 import LF0_REF, MEL_MEAN, MEL_SCALE, BholeTTS2, frame_energy
from .vocoder import MultiPeriodDisc, MultiResDisc, disc_loss, feat_match_loss, gen_adv_loss, mrstft_loss

DEFAULTS = {
    "model": {}, "steps": 200_000, "max_seconds": 24 * 3600, "batch_frames": 6000, "max_batch": 24,
    "max_frames": 1200, "lr": 3e-4, "warmup": 1000, "lr_half_life": 100_000, "grad_clip": 10.0,
    "gan_start": 8000, "gan_ratio": 0.5, "gan_scale_max": 2000.0, "w_fm": 30.0, "crop": 8192, "crops": 2,
    "tf_hold": 3000, "tf_ramp": 7000, "tf_final": 0.0,
    "w": {"dur": 1.0, "pitch": 2.0, "spread": 2.0, "voicing": 1.0, "energy": 1.0, "mel_head": 2.0, "stft": 2.0,
          "mel": 10.0},
    "mpd_ch": [32, 96, 192, 384], "mrd_ch": 32, "log_every": 100, "save_every": 2000, "num_workers": 4,
    "seed": 20261215, "device": None, "depth_probs": None, "grad_ckpt": False, "ema": 0.0,
    "f0": "autocorr", "gan_balance": "head", "gan_ramp": 0,
}
# f0 "pyin" (tiny-voca): targets from <wav>.f0.npy (runs/f0_pyin.py); pitch is continuous (octave outliers and
# unvoiced frames filled by interpolation), vowel frames count as voiced, and the pitch loss trusts real voiced frames
# fully and filled ones at 0.1. gan_balance "wave" (tiny-voca): the GAN gradient is scaled against the reconstruction
# gradient at the output waveform inside the critic crops, ramped in over gan_ramp steps.
VOWELS = set("aeiouæɑɐɒɔəɛɜɪʊʌᵻAIOWYQɚɝ")


def pyin_targets(f0, tok_frames, vowel_tok, window=5, tol=0.45):
    """f0 (T, 2) [log Hz or 0, voiced] -> continuous log Hz (T), trusted (T), voiced incl. vowels (T)."""
    import numpy as np
    lf, vo = f0[:, 0].astype(np.float64), f0[:, 1] > 0.5
    T = len(lf)
    trusted = vo.copy()
    idx = np.where(vo)[0]
    if len(idx):
        v = lf[idx]
        pad = np.pad(v, (window // 2, window // 2), mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, window), axis=1)
        trusted[idx] = np.abs(v - med) <= tol
    good = np.where(trusted)[0]
    cont = np.interp(np.arange(T), good, lf[good]) if len(good) else np.full(T, np.log(200.0))
    tok = np.repeat(np.arange(len(tok_frames)), tok_frames)[:T]
    vowel = np.zeros(T, bool)
    vowel[: len(tok)] = vowel_tok[tok]
    return cont.astype(np.float32), trusted.astype(np.float32), (vo | vowel).astype(np.float32)


def frame_durations(dur_units, n_samples):
    """Kokoro durations (600-sample units) -> integer hop-256 frames per token summing to n_samples // 256 + 1."""
    T = n_samples // TTS_HOP + 1
    edges = torch.round(torch.cumsum(torch.tensor(dur_units, dtype=torch.float64), 0) * 600 / TTS_HOP).long()
    edges[-1] = T
    edges = torch.cummax(edges.clamp(max=T), 0).values
    return torch.diff(edges, prepend=torch.zeros(1, dtype=torch.long))


class TTS2Dataset(Dataset):
    def __init__(self, rows, f0="autocorr"):
        self.rows, self.f0 = rows, f0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        ids = phone_ids(r["phonemes"])
        assert len(ids) == len(r["dur"]), r["path"]
        wav = load(r["path"], TTS_SR)
        dur = frame_durations(r["dur"], wav.numel())
        out = {"ids": torch.tensor(ids), "dur": dur, "wav": wav, "spk": r["spk"]}
        if self.f0 == "pyin":
            import numpy as np
            from .g2p import SYMBOLS
            f0 = np.load(r["path"][:-4] + ".f0.npy")
            vt = np.array([SYMBOLS[i] in VOWELS for i in ids])
            c, t, v = pyin_targets(f0, dur.numpy(), vt)
            out.update(lf0c=torch.from_numpy(c), trusted=torch.from_numpy(t), voiced=torch.from_numpy(v))
        return out


def collate(batch):
    B = len(batch)
    N = max(b["ids"].numel() for b in batch)
    S = max(b["wav"].numel() for b in batch)
    ids, dur = torch.zeros(B, N, dtype=torch.long), torch.zeros(B, N, dtype=torch.long)
    wav = torch.zeros(B, S)
    for i, b in enumerate(batch):
        n = b["ids"].numel()
        ids[i, :n], dur[i, :n], wav[i, : b["wav"].numel()] = b["ids"], b["dur"], b["wav"]
    out = {"ids": ids, "ids_lens": torch.tensor([b["ids"].numel() for b in batch]), "dur": dur,
           "wav": wav, "wav_lens": torch.tensor([b["wav"].numel() for b in batch]),
           "spk": torch.tensor([b["spk"] for b in batch])}
    if "lf0c" in batch[0]:
        T = max(b["lf0c"].numel() for b in batch)
        for k in ("lf0c", "trusted", "voiced"):
            out[k] = torch.zeros(B, T)
            for i, b in enumerate(batch):
                out[k][i, : b[k].numel()] = b[k]
    return out


def lr_at(step, cfg):
    return min(1.0, (step + 1) / cfg["warmup"]) * 0.5 ** (step / cfg["lr_half_life"])


def tf_prob(step, cfg):
    if step < cfg["tf_hold"]:
        return 1.0
    a = min(1.0, (step - cfg["tf_hold"]) / max(1, cfg["tf_ramp"]))
    return 1.0 + a * (cfg["tf_final"] - 1.0)


def crops(y, y_hat, lens, size, n, region=None):
    """n random aligned crops of `size` samples per utterance (shorter utterances are zero-padded).
    region (B, S), if given, is set to 1 where a crop was taken."""
    a, b = [], []
    for i in range(y.shape[0]):
        L = int(lens[i])
        for _ in range(n):
            s = random.randint(0, max(0, L - size))
            ya, yb = y[i, s: s + size], y_hat[i, s: s + size]
            if region is not None:
                region[i, s: s + size] = 1.0
            a.append(F.pad(ya, (0, size - ya.numel()))); b.append(F.pad(yb, (0, size - yb.numel())))
    return torch.stack(a), torch.stack(b)


def main(cfg=None):
    cfg = load_config(cfg, DEFAULTS)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device, amp_dtype, use_amp = device_and_amp(cfg)
    rows = [r for r in read_jsonl(cfg["train_manifest"]) if r["duration"] * TTS_SR / TTS_HOP <= cfg["max_frames"]]
    speakers = json.load(open(cfg["speakers"], encoding="utf-8"))
    print(f"train {len(rows)} utts / {sum(r['duration'] for r in rows) / 3600:.1f} h | {len(speakers)} speakers | "
          f"device {device}", flush=True)
    model = BholeTTS2(len(speakers), **cfg["model"]).to(device)
    n_inf = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in model.mel_head.parameters())
    print(f"params {n_inf / 1e6:.2f}M (inference)", flush=True)
    mpd, mrd = MultiPeriodDisc(ch=cfg["mpd_ch"]).to(device), MultiResDisc(ch=cfg["mrd_ch"]).to(device)
    mel_fn = TTSMel().to(device)
    opt_g = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.8, 0.99), weight_decay=0.01)
    opt_d = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), lr=cfg["lr"], betas=(0.8, 0.99),
                              weight_decay=0.0)
    for st in (getattr(model, "encoder", None), getattr(model, "decoder", None)):
        if hasattr(st, "grad_ckpt"):
            st.grad_ckpt = bool(cfg["grad_ckpt"])
    ema = copy.deepcopy(model).eval().requires_grad_(False) if cfg["ema"] > 0 else None
    ck, log = Checkpointer(cfg["run_dir"], keep=3), MetricsLog(os.path.join(cfg["run_dir"], "metrics.jsonl"))
    step, epoch = 0, 0
    state = ck.load()
    if state:
        model.load_state_dict(state.get("raw", state["model"]))
        if ema is not None:
            ema.load_state_dict(state["model"])
        mpd.load_state_dict(state["mpd"]); mrd.load_state_dict(state["mrd"])
        opt_g.load_state_dict(state["opt_g"]); opt_d.load_state_dict(state["opt_d"])
        step, epoch = state["step"], state["epoch"]
        print(f"resumed at step {step}", flush=True)
    elif cfg.get("init"):  # fine-tune: generator, discriminators and optimisers from a full checkpoint, step 0
        st = torch.load(cfg["init"], map_location=device, weights_only=False)
        model.load_state_dict(st["model"]); mpd.load_state_dict(st["mpd"]); mrd.load_state_dict(st["mrd"])
        opt_g.load_state_dict(st["opt_g"]); opt_d.load_state_dict(st["opt_d"])
        if ema is not None:
            ema.load_state_dict(model.state_dict())
        print(f"init from {cfg['init']} (step {st['step']})", flush=True)

    def save():
        extra = {"raw": model.state_dict()} if ema is not None else {}
        ck.save(step, model=(ema or model).state_dict(), **extra, mpd=mpd.state_dict(), mrd=mrd.state_dict(), opt_g=opt_g.state_dict(),
                opt_d=opt_d.state_dict(), epoch=epoch, config=cfg)

    ac = lambda: torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=amp_dtype, enabled=use_amp)
    fl = lambda xs: [x.float() for x in xs]
    W = cfg["w"]
    t0 = t_log = time.time()
    sums, n_log = {}, 0
    model.train()
    while step < cfg["steps"] and time.time() - t0 < cfg["max_seconds"]:
        batches = bucket_batches([r["duration"] for r in rows], cfg["batch_frames"] * TTS_HOP / TTS_SR,
                                 cfg["max_batch"], seed=cfg["seed"] + epoch)
        dl = DataLoader(TTS2Dataset(rows, cfg["f0"]), batch_sampler=batches, collate_fn=collate,
                        num_workers=cfg["num_workers"], persistent_workers=False)
        for b in dl:
            b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            for g in opt_g.param_groups + opt_d.param_groups:
                g["lr"] = cfg["lr"] * lr_at(step, cfg)
            y = b["wav"]
            T = int(b["dur"].sum(1).max())
            S = (T - 1) * TTS_HOP
            y = F.pad(y, (0, max(0, S - y.shape[1])))[:, :S]
            with torch.no_grad():
                energy = frame_energy(y)[:, :T]
                if "lf0c" in b:  # pyin: continuous pitch everywhere, vowels voiced
                    fit = lambda z: F.pad(z, (0, max(0, T - z.shape[1])))[:, :T]
                    voiced, trusted = fit(b["voiced"]), fit(b["trusted"])
                    target = torch.stack([fit(b["lf0c"]) - LF0_REF, voiced, energy], -1)
                else:
                    lf0 = pitch(y)[:, :T]
                    voiced = (lf0 > 0).float()
                    trusted = None
                    target = torch.stack([torch.where(voiced > 0, lf0 - LF0_REF, torch.zeros_like(lf0)), voiced, energy], -1)
                mel_t = mel_fn(y).transpose(1, 2)[:, :T]
            tf = torch.rand(y.shape[0], device=device) < tf_prob(step, cfg)
            depth = None
            if cfg["depth_probs"]:
                depth = random.choices(range(1, len(cfg["depth_probs"]) + 1), weights=cfg["depth_probs"])[0]
            with ac():
                out = model(b["ids"], b["ids_lens"], b["spk"], b["dur"], target, tf, depth)
            fm_mask = out["frame_mask"].float()
            smask = (torch.arange(S, device=device)[None] < (out["lens"][:, None] - 1) * TTS_HOP).float()
            y_hat = out["wave"].float() * smask
            y = y * smask
            p = out["pros"].float()
            vm = voiced * fm_mask
            msum = lambda x, m: (x * m).sum() / m.sum().clamp(min=1)
            tm = out["tok_mask"].float()
            parts = {
                "dur": msum((out["log_dur"].float() - torch.log1p(b["dur"].float())) ** 2, tm),
                "pitch": msum((p[..., 0] - target[..., 0]).abs(),
                              vm if trusted is None else (trusted + 0.1 * (1 - trusted)) * fm_mask),
                "voicing": msum(F.binary_cross_entropy_with_logits(p[..., 1], voiced, reduction="none"), fm_mask),
                "energy": msum((p[..., 2] - energy).abs(), fm_mask),
                "mel_head": msum((out["mel"].float() - (mel_t - MEL_MEAN) / MEL_SCALE).abs().mean(-1), fm_mask),
            }
            def std(x, m):
                mu = (x * m).sum(1) / m.sum(1).clamp(min=1)
                return (((x - mu[:, None]) ** 2 * m).sum(1) / m.sum(1).clamp(min=1)).clamp(min=1e-8).sqrt()
            parts["spread"] = (std(p[..., 0], vm) - std(target[..., 0], vm)).abs().mean()
            mel_l = msum((mel_fn(y_hat).transpose(1, 2)[:, :T] - mel_t).abs().mean(-1), fm_mask)
            stft_l = mrstft_loss(y_hat, y)
            parts.update(mel=mel_l, stft=stft_l)
            rec = W["mel"] * mel_l + W["stft"] * stft_l
            g_loss = sum(W[k] * v for k, v in parts.items())
            gan = step >= cfg["gan_start"]
            if gan:
                region = torch.zeros_like(y_hat)
                yc, yc_hat = crops(y, y_hat, out["lens"] * TTS_HOP, cfg["crop"], cfg["crops"], region)
                with ac():
                    lr_p, _ = mpd(yc); lf_p, _ = mpd(yc_hat.detach()); lr_r, _ = mrd(yc); lf_r, _ = mrd(yc_hat.detach())
                d_loss = disc_loss(fl(lr_p), fl(lf_p)) + disc_loss(fl(lr_r), fl(lf_r))
                opt_d.zero_grad(set_to_none=True); d_loss.backward(); opt_d.step()
                with ac():
                    lr_p, fr_p = mpd(yc); lf_p, ff_p = mpd(yc_hat); lr_r, fr_r = mrd(yc); lf_r, ff_r = mrd(yc_hat)
                adv = gen_adv_loss(fl(lf_p)) + gen_adv_loss(fl(lf_r))
                fm = feat_match_loss(fr_p, ff_p) + feat_match_loss(fr_r, ff_r)
                gan_l = adv + cfg["w_fm"] * fm
                # balance at the head's weights (the last layer), not at the waveform: measured at the waveform the
                # GAN gradient looked small but reached the parameters ~300x larger than the reconstruction gradient
                if cfg["gan_balance"] == "wave":
                    g_rec = torch.autograd.grad(rec, y_hat, retain_graph=True)[0] * region
                    g_gan = torch.autograd.grad(gan_l, y_hat, retain_graph=True)[0] * region
                else:
                    last = [model.head.harm.weight, model.head.noise.weight]
                    g_rec = torch.cat([g.flatten() for g in torch.autograd.grad(rec, last, retain_graph=True)])
                    g_gan = torch.cat([g.flatten() for g in torch.autograd.grad(gan_l, last, retain_graph=True)])
                ramp = min(1.0, (step - cfg["gan_start"] + 1) / max(cfg["gan_ramp"], 1))
                scale = (cfg["gan_ratio"] * ramp * g_rec.norm() / g_gan.norm().clamp(min=1e-12)).clamp(max=cfg["gan_scale_max"])
                g_loss = g_loss + scale.detach() * gan_l
                parts.update(disc=d_loss.detach(), adv=adv.detach(), fm=fm.detach(), gan_scale=scale.detach())
            if not torch.isfinite(g_loss):
                opt_g.zero_grad(set_to_none=True); continue
            opt_g.zero_grad(set_to_none=True); g_loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt_g.step()
            if ema is not None:
                with torch.no_grad():
                    dec = min(cfg["ema"], (1 + step) / (10 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(pm.detach(), 1 - dec)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)
            step += 1
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v)
            n_log += 1
            if step % cfg["log_every"] == 0:
                now = time.time()
                r = {"step": step, "epoch": epoch, **{k: v / n_log for k, v in sums.items()}, "grad_norm": float(gn),
                     "lr": cfg["lr"] * lr_at(step, cfg), "tf": tf_prob(step, cfg),
                     "steps_per_s": cfg["log_every"] / (now - t_log), "elapsed_h": (now - t0) / 3600,
                     "mem_gb": torch.cuda.max_memory_allocated() / 2**30 if str(device).startswith("cuda") else 0.0}
                print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)
                log.write(r); sums, n_log, t_log = {}, 0, now
            if step % cfg["save_every"] == 0:
                save()
            if step >= cfg["steps"] or time.time() - t0 >= cfg["max_seconds"]:
                break
        epoch += 1
    save()
    save_fp16(cfg["out"], "bhole-tts2", model.config, (ema or model).state_dict())
    print(f"saved -> {cfg['out']} (step {step})", flush=True)
    return {"step": step}


if __name__ == "__main__":
    main()
