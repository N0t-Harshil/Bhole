"""Build the TTS phonemizer: misaki lexicon + trained out-of-vocabulary model -> runs/g2p/g2p.pt"""
import os, sys, time, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bhole.g2p import lexicon_from_misaki, pack_lexicon, train_g2p
D = "runs/kokoro_pkgs/misaki/data"
lex = lexicon_from_misaki(f"{D}/us_gold.json", f"{D}/us_silver.json")
log = lambda m: print(f"[{time.strftime('%H:%M')}] {m}", flush=True)
net, acc = train_g2p(lex, steps=int(sys.argv[1]) if len(sys.argv) > 1 else 30000, device="cuda", log=log)
n = sum(p.numel() for p in net.parameters())
os.makedirs("runs/g2p", exist_ok=True)
torch.save({"lexicon": pack_lexicon(lex), "net": {"config": net.config, "state": {k: v.half() for k, v in net.state_dict().items()}},
            "params": n, "accuracy": acc}, "runs/g2p/g2p.pt")
log(f"{len(lex)} words | net {n/1e6:.2f}M params | held-out word accuracy {acc:.3f} -> runs/g2p/g2p.pt")
