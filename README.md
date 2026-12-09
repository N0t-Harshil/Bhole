<div align="center">

<a href="media/bhole_launch.mp4"><img src="media/poster.jpg" alt="BHOLE launch video" width="820"></a>

# BHOLE

**It listens to everyone, so everyone can be heard.**

Tiny speech-to-text and text-to-speech models, built and trained from scratch on a laptop CPU.
No GPU. No cloud. No borrowed weights.

<!-- countdown:start -->
![release](https://img.shields.io/badge/release-2%20days%20to%20go-C8FF2E?style=for-the-badge&labelColor=0B0B0B)

**2 days** until the full release on **23 December 2026**.
<!-- countdown:end -->

[Watch the launch video](media/bhole_launch.mp4)

</div>

---

## What it is

BHOLE is two small speech models that share one building block (the *Bhole block*). Every layer, the
training loop, the alignment, the language model and the beam search are written in this repo. Nothing
is fine-tuned from an existing model.

Named after Bhole (Lord Shiva), the one who listens to everyone.

| | BHOLE-STT (listens) | BHOLE-TTS (speaks) |
|---|---|---|
| Job | speech → text | text → speech, many voices |
| Parameters | 7.4M | about 7.1M (5.5M acoustic + 1.7M vocoder) |
| Trained on | LibriSpeech, 464 h, 132,553 clips | LibriTTS-R, 247 speakers |
| Status | **done** | **acoustic model done**, vocoder GAN phase next |

About 15M parameters in total. Everything runs fully offline.

## BHOLE-STT results

LibriSpeech **test-clean**, never seen during training:

| Decoding | Word error rate | Character error rate |
|---|---|---|
| Greedy | 19.0% | |
| Beam search + word LM | **12.3%** | **4.6%** |

Measured on the laptop CPU (Intel i5-1135G7) it was trained on:

| | PyTorch | ONNX Runtime, int8 |
|---|---|---|
| On disk | 14.2 MB model + 25.5 MB LM | **8.7 MB** model + 25.5 MB LM |
| RAM to run | about 400 MB with Python + PyTorch | **about 170 MB** (model ~47 MB, LM ~120 MB) |
| Speed | 89× real time | **105× real time**: 10 s of audio in under 0.1 s |
| Word error rate | 12.33% | 12.33% (no loss from int8) |

Trained in two stages over 112,349 steps: 100 h first, then continued on all 464 h.

## How it works

**The Bhole block.** Every model here is a stack of the same block:

```
x ─► norm ─► split-dilation conv ─► + ─► norm ─► windowed attention ─► + ─► norm ─► SwiGLU ─► + ─►
```

- **Split-dilation conv:** one depthwise conv whose channel groups use dilations 1, 2, 4 and 8, so it sees
  four time ranges for the price of one conv.
- **Windowed attention:** each frame attends to ±window frames, with rotary positions, so cost grows
  linearly with audio length.
- **RMSNorm:** can be conditioned on a speaker vector, which is how TTS gets its voices.

**STT:** log-mel → 4× conv subsampling → Bhole blocks → CTC over 29 characters, then CTC prefix beam search
re-ranked by a word 3-gram language model (NumPy only).

**TTS:** characters + speaker → Bhole encoder → duration and pitch predictors → length regulator → Bhole
decoder → mel. The vocoder predicts the STFT magnitude and phase at frame rate and inverts it, with no
upsampling stack, so it is fast on CPU.

**STT trains TTS.** The TTS needs to know when each character is spoken. BHOLE-STT provides that through a
hand-written CTC forced aligner (`bhole/align.py`). Clips the aligner is unsure about are dropped
automatically. No pronunciation dictionary or outside aligner is used anywhere.

## Use it

```bash
pip install -r requirements.txt

# speech -> text
python -m bhole.cli stt --model bhole_stt.pt --lm bhole_lm.npz --audio clip.wav

# text -> speech
python -m bhole.cli tts --model bhole_tts.pt --text "Hello there" --speaker 42 --out hello.wav
python -m bhole.cli speakers --model bhole_tts.pt
```

The model files (`bhole_stt.pt`, `bhole_lm.npz`, `bhole_tts.pt` and the ONNX exports) are published with
the release on **23 December 2026**.

## Train it yourself

The notebooks run the whole pipeline end to end (download → prepare → train → evaluate → export) on
Kaggle, Colab or a local machine:

- `bhole-stt.ipynb`
- `bhole-tts.ipynb`

To run on a local PC without Jupyter (it resumes after a reboot):

```bash
python tools/run_local.py        # STT, in growing-data stages
python tools/run_local_tts.py    # TTS: align with BHOLE-STT, then train acoustic model + vocoder
python tools/export_onnx.py      # ONNX + int8 export
```

## Repo layout

```
bhole/          models, training, data, alignment, language model, CLI
tests/          pytest suite (python -m pytest)
tools/          local runners, ONNX export, notebook builder
docs/specs/     design document
media/          launch video
```

## Roadmap

- [x] BHOLE-STT trained and evaluated (12.3% WER on test-clean)
- [x] int8 ONNX export, 105× real time on CPU
- [x] BHOLE-TTS acoustic model (trained on CPU, 26,601 steps)
- [ ] Vocoder adversarial (GAN) phase on a GPU
- [ ] Release on 23 December 2026
- [ ] Runs in the browser (onnxruntime-web)

Should BHOLE be open source? Open an issue or leave a comment on the launch post and say so.
