"""Shared training helpers: config loading, resumable checkpoints, LR schedule, metrics log."""
import argparse
import glob
import json
import math
import os

import torch


def load_config(cfg=None, defaults=None) -> dict:
    """cfg may be a dict (tests/notebooks) or None (read --config path.json from the command line)."""
    if cfg is None:
        p = argparse.ArgumentParser()
        p.add_argument("--config", required=True)
        with open(p.parse_args().config, encoding="utf-8") as f:
            cfg = json.load(f)
    out = dict(defaults or {})
    for k, v in cfg.items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def device_and_amp(cfg):
    device = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        # real bf16 needs Ampere+; T4/P100 report emulated bf16, which is very slow
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
        return device, dtype, True
    return device, torch.float32, False


def cosine_lr(step: int, warmup: int, total: int, floor: float = 0.01) -> float:
    """LR factor: linear warmup to 1, then cosine down to `floor` at `total`."""
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))


class Checkpointer:
    """last.pt holds everything needed to resume; model_<step>.pt keeps the last `keep` model weights
    for checkpoint averaging."""

    def __init__(self, run_dir, keep: int = 5):
        self.dir, self.keep = str(run_dir), keep
        os.makedirs(self.dir, exist_ok=True)
        self.last = os.path.join(self.dir, "last.pt")

    def save(self, step: int, **state) -> None:
        tmp = self.last + ".tmp"
        torch.save({"step": step, **state}, tmp)
        os.replace(tmp, self.last)  # atomic: a crash mid-save never corrupts last.pt
        if "model" in state:
            torch.save(state["model"], os.path.join(self.dir, f"model_{step:08d}.pt"))
            for old in self._model_files()[: -self.keep]:
                os.remove(old)

    def load(self):
        if not os.path.exists(self.last):
            return None
        return torch.load(self.last, map_location="cpu", weights_only=False)

    def _model_files(self):
        return sorted(glob.glob(os.path.join(self.dir, "model_*.pt")))

    def average_last(self, k: int) -> dict:
        files = self._model_files()[-k:]
        if not files:
            raise FileNotFoundError(f"no model_*.pt in {self.dir}")
        avg = None
        for f in files:
            sd = torch.load(f, map_location="cpu", weights_only=True)
            if avg is None:
                avg = {n: v.clone().float() if v.is_floating_point() else v.clone() for n, v in sd.items()}
            else:
                for n, v in sd.items():
                    if v.is_floating_point():
                        avg[n] += v.float()
        return {n: v / len(files) if v.is_floating_point() else v for n, v in avg.items()}


class MetricsLog:
    def __init__(self, path):
        self.path = str(path)

    def write(self, rec: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")


def save_fp16(path, kind: str, config: dict, state_dict: dict, **extra) -> None:
    torch.save({"kind": kind, "config": config, **extra,
                "model": {k: v.half() if v.is_floating_point() else v for k, v in state_dict.items()}}, path)


def fit_steps(steps: int, done: int, elapsed: float, budget: float, margin: float = 0.97) -> int:
    """Total steps that fit in `budget` seconds at the measured speed (never more than `steps`)."""
    return min(steps, int(done / max(elapsed, 1e-9) * budget * margin))
