"""Depth up-scaling: grow a trained STT (n blocks) to N blocks without changing its output.

Each new block is a copy of the trained block before it, with its three residual output layers
(conv.out, attn.out, ff.w3) zeroed, so it starts as the identity and the grown model's output equals
the old one's. New blocks are spread out: one after each of the first N-n old blocks.
usage: python recipes/grow_stt.py <in bhole_stt.pt> <out.pt> <N>
"""
import copy
import sys

import torch

sys.path.insert(0, ".")
from bhole.stt import BholeSTT  # noqa: E402

src, dst, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
ck = torch.load(src, map_location="cpu", weights_only=False)
cfg = dict(ck["config"])
old = BholeSTT(**cfg)
old.load_state_dict({k: v.float() for k, v in ck["model"].items()})
old.eval()
n = cfg["n"]
assert N > n
blocks = []
for i, b in enumerate(old.blocks.blocks):
    blocks.append(copy.deepcopy(b))
    if i < N - n:
        nb = copy.deepcopy(b)
        for lin in (nb.conv.out, nb.attn.out, nb.ff.w3):
            torch.nn.init.zeros_(lin.weight)
            torch.nn.init.zeros_(lin.bias)
        blocks.append(nb)
cfg["n"] = N
new = BholeSTT(**cfg)
sd = {k: v for k, v in old.state_dict().items() if not k.startswith("blocks.blocks.")}
for j, b in enumerate(blocks):
    sd.update({f"blocks.blocks.{j}.{k}": v for k, v in b.state_dict().items()})
new.load_state_dict(sd)
new.eval()
with torch.no_grad():
    x = torch.randn(2, cfg.get("n_mels", 80), 400)
    lens = torch.tensor([400, 300])
    a, b = old(x, lens), new(x, lens)
    a = a[0] if isinstance(a, tuple) else a
    b = b[0] if isinstance(b, tuple) else b
    print("max diff old vs grown:", (a - b).abs().max().item())
print(f"params {sum(p.numel() for p in old.parameters())/1e6:.2f}M -> {sum(p.numel() for p in new.parameters())/1e6:.2f}M")
out = {k: v for k, v in ck.items() if k not in ("model", "config", "charlm")}
out["config"], out["model"] = cfg, new.state_dict()
torch.save(out, dst)
print("saved", dst)
