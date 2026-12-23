---
license: apache-2.0
language:
  - en
pipeline_tag: text-to-speech
tags:
  - text-to-speech
  - tts
  - automatic-speech-recognition
  - onnx
  - cpu
  - on-device
  - tiny
thumbnail: https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/media/cover.jpg
---

# BHOLE

**Tiny model. Big voice.** English text to speech in 13.7 MB. It runs on an ordinary CPU, offline, and is Apache-2.0.

**[Try it in your browser](https://huggingface.co/spaces/N0t-Harshil/BHOLE)**: nothing to install, and your text stays on your device.

<video controls width="100%" poster="https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/media/cover.jpg" src="https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/media/bhole_update.mp4"></video>

Every voice in the video is BHOLE's own output. [Watch the full launch film](https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/media/bhole_launch.mp4).

| Voice | Sample |
|---|---|
| `heart` (0) | <audio controls src="https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/samples/heart.wav"></audio> |
| `fenrir` (1) | <audio controls src="https://huggingface.co/N0t-Harshil/BHOLE/resolve/main/samples/fenrir.wav"></audio> |

## Try it

No PyTorch and no GPU needed:

```bash
pip install -U huggingface_hub onnxruntime numpy soundfile
hf download N0t-Harshil/BHOLE --local-dir BHOLE
cd BHOLE
python say.py "Hello there. This voice fits in a few megabytes." --voice heart --out hello.wav
```

From Python, inside that folder:

```python
from bhole.onnx_tts import OnnxTTS
import soundfile as sf

tts = OnnxTTS("tts_onnx")
sf.write("hello.wav", tts.say("Hello there.", spk=0, speed=1.0), 24000)   # spk 0 = heart, 1 = fenrir
```

## Numbers

| | BHOLE TTS |
|---|---|
| Parameters | 4.98M, plus a 0.83M pronunciation net |
| Output | 24 kHz, 2 English voices |
| Speed, laptop CPU, 4 threads | 49x real time (PyTorch), 34x (ONNX) |
| Time to first sound | 90 ms median (PyTorch, 4 threads) |
| RAM for the loaded ONNX model | 114 MB, not counting Python. It rises while speaking: about 134 MB for a 3 s line, 266 MB for an 11 s line |

The maintainers of the English [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard)
ran BHOLE themselves on 2,241 sentences: **1.61 % word error rate**, which places it **5th of 54** against the board of
22 Dec 2026. The scores are [public in the pull request](https://github.com/huggingface/open-tts-leaderboard/pull/103);
the board itself does not list BHOLE yet.

| Model | Size | Word error rate (lower is better) | UTMOS naturalness (higher is better) |
|---|---|---|---|
| NeuTTS Mini 1 (#1) | 47M | 1.07 % | 4.40 |
| tiny-voca-english (#2) | 4.5M | 1.10 % | 4.55 |
| **BHOLE, heart (#5)** | **5.0M** | **1.61 %** | **4.44** |
| Kokoro-82M (BHOLE's teacher, #9) | 82M | 1.84 % | 4.51 |
| Qwen3-TTS 1.7B | 1.9B | 2.87 % | 4.43 |
| Chatterbox | 800M | 3.75 % | 4.41 |
| Voxtral-4B-TTS | 4.0B | 3.96 % | 4.28 |

They ran the heart voice only; in our own run fenrir was slightly behind (UTMOS 4.21).

## Speech to text (add-on)

`stt.pt` is a small English speech recogniser (10.1M parameters, 22.4 MB with its language model). It gets 10.5 % word error rate
on LibriSpeech test-clean, but **28.1 % averaged over the Open ASR Leaderboard's 8 English sets**, far behind Whisper. Use it for
clear, read speech and for experiments, not for noisy audio or meetings.

```bash
pip install torch torchaudio soundfile numpy
python -m bhole.cli stt --model stt.pt --audio hello.wav
python -m bhole.cli tts --model tts.pt --text "Hello there." --speaker 1 --out hello.wav   # PyTorch TTS
```

## Files

| File | Size | What |
|---|---|---|
| `tts_onnx/` | 26 MB | TTS for ONNX Runtime, no PyTorch |
| `tts.pt` | 13.7 MB | TTS for PyTorch |
| `stt.pt` | 22.4 MB | Speech to text for PyTorch, with its language model |
| `bhole/`, `say.py` | | The code that runs them |

## Limits

- English only, two fixed voices, no voice cloning.
- Numbers, dates and acronyms are its weakest spot. Write them out as words if one is read wrongly.
- Rare names can be mispronounced.

## How it was made

Both networks were written and trained from scratch. The TTS is distilled: all its training audio was generated with
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) (voices `af_heart` and `am_fenrir`), so its voices imitate Kokoro's. No Kokoro
weights are included. The pronunciation dictionary is from [misaki](https://github.com/hexgrad/misaki), and the waveform head builds on ideas from
[tiny-voca](https://huggingface.co/n4ze3m/tiny-voca). The STT learned from LibriSpeech, People's Speech, AMI and VoxPopuli, partly re-transcribed by
[Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf). See `NOTICE` for all credits.

Code, training recipes and full benchmarks: [github.com/N0t-Harshil/Bhole](https://github.com/N0t-Harshil/Bhole)

Licence: Apache-2.0.
