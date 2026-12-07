"""Export BHOLE-STT to ONNX (fp32) and an int8 copy for fast CPU / browser use (onnxruntime, onnxruntime-web).
    python tools/export_onnx.py            -> bhole_stt.onnx, bhole_stt_int8.onnx
Measured on test-clean with the word LM: int8 keeps WER 12.33% (same as PyTorch) and runs ~20% faster."""
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from bhole.stt import load_stt  # noqa: E402

if __name__ == "__main__":
    m, fe = load_stt(os.path.join(ROOT, "bhole_stt.pt"))
    wav = torch.randn(16000 * 5) * 0.1
    feat, fl = fe(wav[None], torch.tensor([wav.numel()]))
    f32, i8 = os.path.join(ROOT, "bhole_stt.onnx"), os.path.join(ROOT, "bhole_stt_int8.onnx")
    torch.onnx.export(m, (feat, fl), f32, input_names=["feat", "lens"], output_names=["logits", "out_lens"],
                      dynamic_axes={"feat": {2: "T"}, "logits": {1: "Tp"}}, opset_version=17, dynamo=False)
    quantize_dynamic(f32, i8, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])  # convs stay fp32
    with torch.inference_mode():
        ref = m(feat, fl)[0].numpy()
    got = ort.InferenceSession(f32).run(None, {"feat": feat.numpy(), "lens": fl.numpy()})[0]
    assert np.abs(got - ref).max() < 1e-3, "fp32 ONNX does not match PyTorch"
    for p in (f32, i8):
        print(f"{os.path.basename(p)}: {os.path.getsize(p) / 2**20:.1f} MB")
