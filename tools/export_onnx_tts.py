"""Export the BHOLE TTS (weights/tts.pt) to ONNX for a PyTorch-free runtime (bhole/onnx_tts.py: ONNX Runtime + NumPy).
    python tools/export_onnx_tts.py      -> weights/tts_onnx/ + weights/tts_onnx.zip, checked against PyTorch
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bhole.g2p import build_g2p, phone_ids  # noqa: E402
from bhole.tts2 import LF0_REF, BholeTTS2  # noqa: E402

OUT = os.path.join(ROOT, "weights", "tts_onnx")


class Enc(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids, spk):
        mask = torch.ones_like(ids, dtype=torch.bool)
        h = self.m.encoder(self.m.tok(ids) + self.m.spk_tok(spk)[:, None], mask, None)
        return h, self.m.dur(h, mask)


class Dec(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, feat, spk):
        m = self.m
        mask = torch.ones(x.shape[:2], dtype=torch.bool)
        c = m.spk_c(spk)
        x = x + m.frame_pos(feat) + m.spk_frame(spk)[:, None]
        ph = m.prosody(x, mask, c)
        hp = m.hard(m.pros_out(ph))
        y = m.decoder(ph + m.pros_in(hp), mask, c)
        return m.head.harm(y), m.head.noise(y), hp


def _mha(att, q_in, kv_in, mask=None):
    """nn.MultiheadAttention (batch_first) with plain ops, so ONNX keeps the sequence length dynamic."""
    d, H = att.embed_dim, att.num_heads
    W, bias = att.in_proj_weight, att.in_proj_bias
    q = q_in @ W[:d].T + bias[:d]
    k = kv_in @ W[d:2 * d].T + bias[d:2 * d]
    v = kv_in @ W[2 * d:].T + bias[2 * d:]
    sh = lambda t: t.reshape(t.shape[0], t.shape[1], H, d // H).transpose(1, 2)
    q, k, v = sh(q), sh(k), sh(v)
    w = q @ k.transpose(-1, -2) / (d // H) ** 0.5
    if mask is not None:
        w = w + mask
    o = (w.softmax(-1) @ v).transpose(1, 2)
    return att.out_proj(o.reshape(o.shape[0], o.shape[1], d))


def _ff(layer, x):
    return layer.linear2(torch.relu(layer.linear1(x)))


class G2PEnc(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.n = net

    def forward(self, x):
        h = self.n._src(x)
        for L in self.n.net.encoder.layers:  # norm_first layers
            z = L.norm1(h)
            h = h + _mha(L.self_attn, z, z)
            h = h + _ff(L, L.norm2(h))
        return self.n.net.encoder.norm(h)


class G2PDec(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.n = net

    def forward(self, y, mem):
        T = y.shape[1]
        causal = torch.triu(torch.full((T, T), float("-inf")), 1)
        h = self.n.tgt(y) + self.n.pos(torch.arange(T))
        for L in self.n.net.decoder.layers:
            z = L.norm1(h)
            h = h + _mha(L.self_attn, z, z, causal)
            h = h + _mha(L.multihead_attn, L.norm2(h), mem)
            h = h + _ff(L, L.norm3(h))
        return self.n.out(self.n.net.decoder.norm(h)[:, -1])


def export(mod, args, path, names, outs, dyn):
    mod.eval()  # a fresh wrapper is in training mode, and export would put the wrapped model back into it
    torch.onnx.export(mod, args, path, input_names=names, output_names=outs, dynamic_axes=dyn, opset_version=17,
                      dynamo=False)
    print(f"{os.path.basename(path)}: {os.path.getsize(path) / 2**20:.1f} MB")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    os.makedirs(OUT, exist_ok=True)
    ck = torch.load(os.path.join(ROOT, "weights", "tts.pt"), map_location="cpu", weights_only=True)
    a = ck["acoustic"]
    m = BholeTTS2(**a["config"])
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in a["model"].items()})
    m.eval()
    g = build_g2p(ck["g2p"])
    o = lambda f: os.path.join(OUT, f)

    ids = torch.tensor([phone_ids(g.phonemize("Hello there, this is a test of the exporter."))])
    spk = torch.tensor([0])
    export(Enc(m), (ids, spk), o("tts_encoder.onnx"), ["ids", "spk"], ["h", "log_dur"],
           {"ids": {1: "N"}, "h": {1: "N"}, "log_dur": {1: "N"}})
    h, log_dur = Enc(m)(ids, spk)
    frames = torch.round(torch.expm1(log_dur)).clamp(1, 400).long()
    from bhole.tts2 import expand
    x, feat, _ = expand(h, frames)
    export(Dec(m), (x, feat, spk), o("tts_decoder.onnx"), ["x", "feat", "spk"], ["harm", "noise", "hp"],
           {"x": {1: "T"}, "feat": {1: "T"}, "harm": {1: "T"}, "noise": {1: "T"}, "hp": {1: "T"}})
    net = g.net.eval()
    xw = torch.tensor([[1, 5, 6, 7, 8, 2]])
    export(G2PEnc(net), (xw,), o("g2p_encoder.onnx"), ["x"], ["mem"], {"x": {1: "L"}, "mem": {1: "L"}})
    mem = G2PEnc(net)(xw)
    export(G2PDec(net), (torch.tensor([[1, 9, 10]]), mem), o("g2p_decoder.onnx"), ["y", "mem"], ["logits"],
           {"y": {1: "T"}, "mem": {1: "L"}})
    open(o("lexicon.gz"), "wb").write(ck["g2p"]["lexicon"])
    json.dump({"speakers": ck["speakers"], "g2p_max_len": net.max_len, "sample_rate": 24000},
              open(o("tts.json"), "w", encoding="utf-8"), indent=1)

    # ---- check against PyTorch: same phonemes for OOV words, same waveform for a fixed noise
    from bhole.onnx_tts import OnnxTTS, head
    rt = OnnxTTS(OUT)
    words = ["Ranaldo", "Bhattacharya", "Eschscholtz", "zorblat", "Gowanda"]
    for w in words:  # one word at a time, as G2P.word() calls it
        assert rt.g2p.net.predict([w]) == net.predict([w]), (w, rt.g2p.net.predict([w]), net.predict([w]))
    text = "On the 23rd of December, BHOLE speaks for the first time: 4.98 million parameters, no GPU needed."
    assert rt.g2p.phonemize(text) == g.phonemize(text)
    for s in (0, 1):
        ids = torch.tensor([phone_ids(g.phonemize(text))])
        st = torch.tensor([s])
        h, ld = m.encode(ids, torch.tensor([ids.shape[1]]), st)
        fr = torch.round(torch.expm1(m.dur(h, ld))).clamp(1, 400).long()
        y, p, hp, _, _ = m.frames(h, fr, st, m.spk_c(st))
        T = y.shape[1]
        noise = torch.randn(1, (T - 1) * 256)
        orig = torch.randn
        torch.randn = lambda *a, **k: noise
        ref = m.head(y, hp[..., 0] + LF0_REF, torch.ones_like(hp[..., 1]), random_phase=False)[0].clamp(-1, 1).numpy()
        torch.randn = orig
        got = rt.say(text, s, noise=noise[0].double().numpy())
        assert got.shape == ref.shape, (got.shape, ref.shape)
        err = np.abs(got - ref).max()
        print(f"speaker {s}: {len(got) / 24000:.2f} s, max |onnx - torch| = {err:.2e}, rms ratio "
              f"{np.sqrt((got ** 2).mean() / (ref ** 2).mean()):.4f}")
        assert err < 1e-2
    total = sum(os.path.getsize(o(f)) for f in os.listdir(OUT))
    print(f"tts_onnx/: {total / 2**20:.1f} MB")
    import zipfile
    with zipfile.ZipFile(OUT + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(OUT)):
            z.write(o(f), "tts_onnx/" + f)
    print(f"tts_onnx.zip: {os.path.getsize(OUT + '.zip') / 2**20:.1f} MB")
