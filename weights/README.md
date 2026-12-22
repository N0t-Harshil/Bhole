# weights/

The release model files. They are not in git. From the repo root, download them from
[Hugging Face](https://huggingface.co/N0t-Harshil/BHOLE):

```bash
pip install -U huggingface_hub
hf download N0t-Harshil/BHOLE --include "*.pt" --include "tts_onnx/*" --local-dir weights
```

| File | Size | What |
|---|---|---|
| `tts.pt` | 13.7 MB | BHOLE TTS (PyTorch): network + pronunciation dictionary + G2P net + 2 voices |
| `tts_onnx/` | 24.9 MB | BHOLE TTS for ONNX Runtime + NumPy |
| `stt.pt` | 22.4 MB | BHOLE STT (PyTorch) with its built-in character language model |
| `stt.onnx` | 40.3 MB | BHOLE STT network, fp32 (not on Hugging Face, rebuild it as below) |
| `stt_int8.onnx` | 13.2 MB | BHOLE STT network, int8 (not on Hugging Face, rebuild it as below) |

```bash
python -m bhole.cli tts --model weights/tts.pt --text "Hello there." --speaker 0 --out hello.wav
python -m bhole.cli stt --model weights/stt.pt --audio hello.wav
```

Rebuild the ONNX files from the `.pt` files with `python tools/export_onnx.py` and `python tools/export_onnx_tts.py`.
