# weights/

The release model files. They are not in git: download them from the
[Releases](https://github.com/N0t-Harshil/Bhole/releases) page and put them here.

| File | Size | What |
|---|---|---|
| `tts.pt` | 13.7 MB | BHOLE TTS (PyTorch): network + pronunciation dictionary + G2P net + 2 voices |
| `tts_onnx.zip` | 14.5 MB | BHOLE TTS for ONNX Runtime + NumPy; unzip here to get `tts_onnx/` |
| `stt.pt` | 22.4 MB | BHOLE STT (PyTorch) with its built-in character language model |
| `stt.onnx` | 40.3 MB | BHOLE STT network, fp32 |
| `stt_int8.onnx` | 13.2 MB | BHOLE STT network, int8 |

```bash
python -m bhole.cli tts --model weights/tts.pt --text "Hello there." --speaker 0 --out hello.wav
python -m bhole.cli stt --model weights/stt.pt --audio hello.wav
```

Rebuild the ONNX files from the `.pt` files with `python tools/export_onnx.py` and `python tools/export_onnx_tts.py`.
