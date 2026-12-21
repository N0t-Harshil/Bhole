# BHOLE model card

Two small English speech models, written and trained from scratch in this repo on one laptop
(RTX 5070 Laptop, 8 GB; 28-core CPU). Released 23 December 2026.

| | **BHOLE TTS** (text → speech) | **BHOLE STT** (speech → text) |
|---|---|---|
| File | `tts.pt` (13.7 MB) | `stt.pt` (22.4 MB) |
| ONNX | `tts_onnx.zip` (14.5 MB zipped, 24.9 MB unpacked) | `stt.onnx` (40.3 MB), `stt_int8.onnx` (13.2 MB) |
| Parameters | 4.98M network + 0.83M G2P net | 10.11M network + 1.00M char LM |
| Audio | 24 kHz out, 2 voices | 16 kHz in |
| Open leaderboard | 2.52 % WER, UTMOS 4.44 (heart) | 28.10 % avg WER (with LM) |
| Speed (CPU) | 49× real time (4 threads) | 35× real time with LM (beam search) |
| Role | the main release | a free add-on, to be improved later |

Full numbers and every earlier version: [BENCHMARK.md](BENCHMARK.md).

---

## 1. BHOLE TTS

### What it does
English text in, a 24 kHz waveform out, in one network: no mel spectrogram, no separate vocoder.
Two voices: `0` = heart (female), `1` = fenrir (male).

```
text ─► verbalizer (numbers, dates, money, units, codes …)
     ─► G2P: pronunciation dictionary → suffix rules → small neural net for unknown words
     ─► phonemes (with stress and punctuation)
     ─► encoder: 3 Bhole blocks × 4 loops ─► durations
     ─► frames ─► prosody stack (2 blocks): per frame pitch (F0), voicing, energy
     ─► decoder: 5 Bhole blocks × 4 loops (adaptive depth), conditioned on the prosody
     ─► cepstral source-filter head ─► waveform
```

- **Bhole block:** RMSNorm → split-dilation depthwise conv (dilations 1/2/4/8) → windowed attention with
  rotary positions → SwiGLU. Blocks are *looped*: the same weights run 4 times, so depth costs no parameters.
  The decoder can stop looping early, frame by frame, once a frame stops changing (adaptive depth).
- **Head (no neural vocoder):** a band-limited pulse train at the predicted F0, shaped in the STFT domain by a
  per-half-frame complex-cepstrum filter (80 minimum-phase + 16 maximum-phase coefficients, so it sets both
  magnitude and phase), plus white noise through a 32-coefficient filter. It has almost no parameters.
- **Width:** d = 176, 4 attention heads, token window 32, frame window 64, hop 256 at 24 kHz.

### Size

| Part | Parameters | In `tts.pt` |
|---|---|---|
| Acoustic network (encoder, durations, prosody, decoder, head) | 4,979,054 | fp16 |
| G2P out-of-vocabulary net (transformer, 2+2 layers, d 128) | 831,206 | fp16 |
| Pronunciation dictionary | 183,561 words | gzip, 1.3 MB |
| **File** | | **13.7 MB** |

### Training data and teacher
- **Voices come from a teacher.** All training audio was generated with **Kokoro-82M** (hexgrad, Apache-2.0),
  voices `af_heart` and `am_fenrir`: 50,785 clips, 84.0 h. Kokoro was driven with the phonemes of BHOLE's
  own G2P, and its predicted durations give exact phoneme timings. BHOLE TTS is therefore a distilled model,
  not one trained on human recordings.
- **Pitch** targets from pYIN on the Kokoro audio.
- **G2P dictionary:** misaki US gold + silver lexicon (hexgrad/misaki, Apache-2.0), the alphabet Kokoro reads.
  The out-of-vocabulary net was trained here on that dictionary (71.8 % exact-word accuracy on held-out words).

### Training
- Recipe ideas from **tiny-voca** (n4ze3m, Apache-2.0): cepstral min/max-phase head, a prosody stack predicting
  F0 / voicing / energy, teacher forcing ramped to zero, an adaptive GAN ratio, phonemes with stress + punctuation.
- Two stages on the same data: an earlier run (tts3) from scratch, then 150,000 more steps (TTS4, this release):
  AdamW lr 2e-4 (half-life 60k steps), waveform losses + waveform GAN (ratio 0.7), EMA 0.999, random loop depth
  1–4 per step (so every depth works), gradient checkpointing, batches of ~6,500 frames.
- A later run (TTS5: +120k steps on 71 h more Kokoro data) did not beat it, so TTS4 is the release.

### Results
Open TTS Leaderboard sets (2,241 sentences), our own run of the leaderboard's code: Qwen3-ASR-1.7B transcribes
→ WER; UTMOS22 → naturalness.

| Voice | Avg WER, 5 sets (headline) | Avg WER, 4 sets (no Gradium) | UTMOS22 |
|---|---|---|---|
| heart | **2.52 %** | **0.78 %** | **4.44** |
| fenrir | 2.60 % | 0.80 % | 4.21 |

Next to the published board (18 Dec 2026, 52 models), heart would rank **15th** on the headline WER and **16th**
without Gradium. It sits ahead of Qwen3-TTS 1.7B (3.08), Pocket-TTS (3.27), VibeVoice-Realtime (3.65),
CosyVoice3 (3.81), Chatterbox (3.84) and Voxtral-4B (4.22). Its UTMOS is within 0.07 of Kokoro-82M, its 16×
larger teacher.

**Speed, one sentence at a time** (348 sentences, 1,729 s of audio):

| Runtime | RTFx | Median latency | Peak RAM |
|---|---|---|---|
| PyTorch, CPU 1 thread | 22.2 | 188 ms | 713 MB |
| PyTorch, CPU 4 threads | 49.4 | 90 ms | 771 MB |
| PyTorch, GPU (RTX 5070 Laptop) | 65.2 | 73 ms | 102 MB VRAM |
| ONNX Runtime + NumPy, CPU 1 thread | 21.1 | 180 ms | |
| ONNX Runtime + NumPy, CPU 4 threads | 33.7 | 117 ms | **269 MB** (no PyTorch) |

BHOLE does not stream: latency is the time to generate the whole sentence.

### Limits
- English only, 2 voices, no voice cloning.
- Hard text (numbers, dates, acronyms, codes, URLs) is the weak spot: 9.5 % WER on the Gradium hard sentences,
  against about 4.5 % for the best small model. Rare names the dictionary lacks are guessed by the G2P net.
- The voices imitate Kokoro's `af_heart` and `am_fenrir`.

---

## 2. BHOLE STT

### What it does
16 kHz English speech in, lower-case text out (29 characters: a–z, space, apostrophe).

```
audio ─► 80-band log-mel ─► 4× conv subsampling ─► 22 Bhole blocks × 2 loops (d 176) ─► CTC over 29 characters
      ─► CTC prefix beam search with a built-in character language model (GRU, 1.0M params)
```

The language model lives in the same file, so there is no separate LM download. Greedy decoding (no LM) is
also available and faster.

### Size

| Part | Parameters | In `stt.pt` |
|---|---|---|
| Acoustic network | 10,107,357 | fp16 |
| Character language model (2-layer GRU, 320 wide) | 998,045 | |
| **File** | | **22.4 MB** |

### Training data and teacher

| Data | Hours | Labels |
|---|---|---|
| LibriSpeech 960 h (read books) | 961 | human |
| People's Speech, AMI meetings, VoxPopuli (parliament) | 500 | mostly re-transcribed by **Qwen3-ASR-1.7B** (teacher) |
| **Training total** | **1,461** | |
| Fine-tune set (LibriSpeech, AMI, VoxPopuli; disjoint) | 50 | human |

The noisy original transcripts of the non-LibriSpeech sets were replaced with Qwen3-ASR-1.7B transcripts
(497 h relabelled). The char LM was trained on the LibriSpeech LM text plus the training transcripts.

### Training
Grown in rounds: 5.6M (12 blocks × 2 loops) trained on 1,461 h → grown to 22 blocks (new blocks start as
identity) and trained 18 h → fine-tuned 3 h on the 50 h human set → char LM weights tuned on a mixed dev set.
CTC loss, SpecAugment, speed perturbation, AdamW lr 2e-4.

### Results
Open ASR Leaderboard, 8 English sets, the leaderboard's own normalizer:

| Decoding | AMI | Earn22 | Giga | LS clean | LS other | SPGI | TED | VoxPop | **Avg** | CPU RTFx |
|---|---|---|---|---|---|---|---|---|---|---|
| Greedy | 42.91 | 59.96 | 42.08 | 16.71 | 32.15 | 43.21 | 28.58 | 29.86 | **36.93** | 49.5 |
| Built-in char LM | 34.72 | 48.27 | 33.78 | 10.47 | 23.45 | 32.46 | 20.73 | 20.90 | **28.10** | 34.6 |

Against published models (same 8 sets): Whisper tiny.en (38M) ~12.8, Moonshine tiny (27M) ~12.7, Whisper
large-v3 (1.55B) 7.44. BHOLE STT is 3–4× smaller than the smallest of them and trained on about 0.2 % of
Whisper's audio. It is clearly behind them, and it is released as an add-on.

**ONNX** (acoustic network only; beam search + char LM stay in Python), 200 LibriSpeech test-clean clips,
4 CPU threads:

| Runtime | File | Greedy WER | Acoustic RTFx | Peak RAM |
|---|---|---|---|---|
| PyTorch | 22.4 MB (incl. LM) | 18.43 % | 92 | |
| ONNX fp32 | 40.3 MB | 18.43 % | 110 | |
| ONNX int8 | 13.2 MB | 18.48 % | 130 | 179 MB (30 s clip) |

### Limits
English only. Accented, noisy, conversational and financial speech are much harder for it than read speech.
No punctuation, no capitals, no numbers as digits. Input longer than 30 s is cut into 30 s chunks.

---

## 3. Use

```bash
python -m bhole.cli tts --model weights/tts.pt --text "Hello there." --speaker 0 --out hello.wav
python -m bhole.cli stt --model weights/stt.pt --audio hello.wav            # built-in LM
python -m bhole.cli stt --model weights/stt.pt --audio hello.wav --greedy   # fastest
```

TTS without PyTorch (`pip install onnxruntime numpy soundfile`, unzip `weights/tts_onnx.zip` in `weights/`):

```python
from bhole.onnx_tts import OnnxTTS
import soundfile as sf
tts = OnnxTTS("weights/tts_onnx")
sf.write("hello.wav", tts.say("Hello there.", spk=0), 24000)
```

## 4. Credits and licences of what BHOLE learned from
- **Kokoro-82M** (hexgrad, Apache-2.0): the TTS teacher; every training clip of the TTS was generated with it.
- **misaki** (hexgrad, Apache-2.0): the pronunciation dictionary inside `tts.pt`.
- **tiny-voca** (n4ze3m, Apache-2.0): the TTS recipe ideas (cepstral source-filter head, prosody stack, training schedule).
- **Qwen3-ASR-1.7B** (Qwen, Apache-2.0): the STT teacher (relabelled 497 h) and the WER judge in the TTS benchmark.
- **UTMOS22** (SpeechMOS): naturalness judge. **Open ASR / Open TTS Leaderboards** (Hugging Face): test sets and code.
- Datasets: LibriSpeech, People's Speech, AMI, VoxPopuli.

## 5. Licence
Apache-2.0 (code and model files). Third-party credits and licences: [NOTICE](NOTICE).
