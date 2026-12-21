"""Export the BHOLE STT acoustic model (log-mel -> CTC logits) to ONNX (fp32) and an int8 copy for fast CPU /
browser use (onnxruntime, onnxruntime-web). The built-in char LM and beam search stay in Python (bhole.lm).
    python tools/export_onnx.py            -> weights/stt.onnx, weights/stt_int8.onnx"""
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bhole.stt import load_stt  # noqa: E402


def drop_weight_aliases(path):
    """Looped (shared) layers export as Identity(weight) aliases; the int8 quantizer would then keep every fp32
    weight as well. Point the consumers at the weight itself and drop the Identity nodes."""
    import onnx
    m = onnx.load(path)
    inits = {i.name for i in m.graph.initializer}
    alias = {n.output[0]: n.input[0] for n in m.graph.node if n.op_type == "Identity" and n.input[0] in inits}
    keep = [n for n in m.graph.node if not (n.op_type == "Identity" and n.output[0] in alias)]
    for n in keep:
        for k, name in enumerate(n.input):
            if name in alias:
                n.input[k] = alias[name]
    del m.graph.node[:]
    m.graph.node.extend(keep)
    onnx.save(m, path)

if __name__ == "__main__":
    m, fe = load_stt(os.path.join(ROOT, "weights", "stt.pt"))
    wav = torch.randn(16000 * 5) * 0.1
    feat, fl = fe(wav[None], torch.tensor([wav.numel()]))
    f32, i8 = os.path.join(ROOT, "weights", "stt.onnx"), os.path.join(ROOT, "weights", "stt_int8.onnx")
    torch.onnx.export(m, (feat, fl), f32, input_names=["feat", "lens"], output_names=["logits", "out_lens"],
                      dynamic_axes={"feat": {2: "T"}, "logits": {1: "Tp"}}, opset_version=17, dynamo=False)
    drop_weight_aliases(f32)
    quantize_dynamic(f32, i8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])  # convs stay fp32
    with torch.inference_mode():
        ref = m(feat, fl)[0].numpy()
    got = ort.InferenceSession(f32).run(None, {"feat": feat.numpy(), "lens": fl.numpy()})[0]
    assert np.abs(got - ref).max() < 1e-3, "fp32 ONNX does not match PyTorch"
    for p in (f32, i8):
        print(f"{os.path.basename(p)}: {os.path.getsize(p) / 2**20:.1f} MB")
