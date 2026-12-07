# Bhole — own small TTS + STT on one shared block design

Date: 2026-11-22 · Status: draft v2 for approval (adds multi-speaker TTS and "beat" targets)

## Intent and why

Build a speech-to-text model and a multi-speaker text-to-speech model **entirely from scratch** — own
architecture, own training pipeline, no pretrained weights and no outside model anywhere in the
pipeline. Purpose is **learning and portfolio**: the person should be able to explain every part, and
the result should be a clear, memorable story backed by numbers. Both models must be **small enough to
run on a normal CPU**.

The two models are **separate** (chosen over a single shared model) so each task loads only what it
needs and uses fewer resources.

Portfolio story: *"One building block I designed, used in two tiny models. My ~9M-param STT beats
Whisper-tiny (39M) on LibriSpeech at a quarter of the size. It then labels the training audio for my
multi-speaker TTS, so the whole system bootstraps itself from raw audio + text with nothing borrowed.
Both run faster than real time on a CPU."*

## Goals

1. **Bhole block** — one original neural building block, used by every model below.
2. **Bhole-STT** — audio → text, ≤ 10M params, greedy CTC on characters, trained on full
   LibriSpeech 960 h.
3. **Bhole-TTS** — text + speaker id → speech, **multi-speaker** (LibriTTS-R voices, picked by id),
   acoustic model ≤ 6M params + vocoder ≤ 2M params.
4. **Self-made alignment** — Bhole-STT provides per-character timing for TTS training (replaces the
   wav2vec2 aligner); letters instead of phonemes (replaces the dizione G2P).
5. **CPU inference** faster than real time on a laptop CPU (target RTF < 0.2, default threads).
6. **Beat targets** (see Evaluation for exact rules):
   - STT target: lower greedy WER than **Whisper-tiny (39M)** on LibriSpeech test-clean and
     test-other, with ≤ 10M params and faster CPU inference.
   - STT stretch: also beat **Moonshine-tiny (27M)** and Whisper-tiny.en (Moonshine-tiny is roughly
     4.5 % on test-clean, so this is close and not promised).
   - TTS: better round-trip intelligibility than **tiny-voca (4.5M, `tail-tts.ipynb`)** at a similar
     size, and faster than real time on CPU.
7. **Evidence**: benchmark JSON + comparison tables + audio samples per voice.

## Non-goals

- Cloning a new voice from a short clip (zero-shot speaker adaptation). Voices are the training speakers.
- Streaming / real-time microphone mode.
- Languages other than English.
- Language-model decoding or beam search for STT (greedy only — makes the Whisper comparison stricter
  for us, not easier).
- Matching the naturalness of large TTS (Kokoro 82M, Piper); we only report the size gap.
- ONNX / mobile export (possible stretch later).

## Anti-goals (failure even if it "works")

- Any pretrained weights or external model in training or inference (aligner, G2P, vocoder, codec,
  speaker encoder).
- Using a ready-made architecture class (e.g. `torchaudio.models.Conformer`). Torch layers
  (`nn.Conv1d`, `nn.Linear`, …) and torchaudio *transforms/functional* (mel, STFT, resample) are fine.
- A model that needs a GPU to run.
- An unfair "win": comparing on data our model was trained on, or hiding where we lose.
- Code the person can't follow: every module stays short and commented.

## Constraints

- Training: one **A100** on the person's Jupyter server (Linux, torch 2.5.1+cu121), total budget
  **2–3 days** across all models:
  STT ≈ 30–36 h · TTS acoustic ≈ 12 h · vocoder ≈ 12 h · remainder for reruns.
  Every stage must resume from checkpoint (server sessions can drop).
- Inference: Windows/Linux CPU with only `torch`, `torchaudio`, `numpy`, `soundfile`.
- Evaluation of comparison models (Whisper-tiny, Moonshine-tiny) may download them **only in the
  benchmark cell**, never in training or in our inference path.
- Data (all public, downloaded by the notebooks):
  - STT: LibriSpeech train-clean-100 + train-clean-360 + train-other-500 (960 h); dev/test clean+other.
  - TTS: LibriTTS-R train-clean-100 + train-clean-360 (≈ 245 h, ≈ 1,150 speakers, 24 kHz).
  - Disk: ≈ 120 GB for archives + extracted audio.
- Project folder is not a git repo; code lives in the project folder.

## Approaches considered

| | Approach | Trade-off | Decision |
|---|---|---|---|
| A | **Twins** — one shared block design, two separate models | Easiest to train; each runs alone with low resources | **Chosen** — separate models for separate tasks, lower resource use |
| B | One model, two directions (shared core, joint + listen-back training) | One file, strongest story; harder to train; both directions always loaded | Rejected — always loads both directions |
| C | Own audio codec + tiny token model for both directions | Modern style; needs scale, slow autoregressive TTS on CPU | Rejected — too slow/weak at this size |

Multi-speaker options: **speaker-id table (chosen)** vs speaker encoder for voice cloning (rejected:
much harder, separate problem).

## Design

### 1. Bhole block (shared building block)

Input/output `(B, T, d)`, with a padding mask, optional conditioning vector `c` (used for speaker in
TTS). Three pre-norm residual sub-layers:

1. **Split-dilation conv** — norm → pointwise expand to 2d → GLU → depthwise conv (kernel 5) with the
   channels split into 4 groups at dilations 1, 2, 4, 8 (several time ranges for the cost of one
   depthwise conv) → pointwise back to d.
2. **Windowed attention** — norm → multi-head self-attention limited to ±W frames (default W=32), rotary
   positions. Cost is linear in length, so long audio stays cheap on CPU.
3. **SwiGLU feed-forward** — norm → SwiGLU (hidden 2.5·d) → d.

Norm is RMSNorm; when `c` is given it becomes **conditional RMSNorm** (scale and shift predicted from
`c`), which is how speaker identity enters every block. Params ≈ 14.5·d² per block.
All in one file, from torch primitives.

### 2. Bhole-STT

- 16 kHz audio → 80-bin log-mel (25 ms / 10 ms) → per-utterance normalisation.
- Two strided Conv1d layers (4× → 40 ms frames) → **Bhole blocks** (start: d=176, N=16 ≈ 7.5M; may grow
  to ≤ 10M) → Linear → CTC over characters (blank, space, apostrophe, a–z).
- Training: SpecAugment, speed perturbation (0.9/1.0/1.1), bf16, length-bucketed batches,
  warmup + cosine LR, checkpoint averaging of the last few saves at the end.
- Greedy decoding only.
- Internal milestones: test-clean WER < 6 % after the 960 h run (Whisper-tiny is roughly 7–8 % on
  test-clean; the exact figure is measured by us, see Evaluation).

### 3. Self-made alignment (STT → TTS labels)

- LibriTTS-R audio resampled to 16 kHz → Bhole-STT CTC posteriors → **hand-written Viterbi forced
  alignment** of the transcript (normalised to our character set). `torchaudio.functional.forced_align`
  may be used only as a test oracle.
- Character durations: each character spans from its first aligned frame to the next character's first
  frame ("spike-to-spike"), converted from 40 ms STT frames to TTS mel frames.
- Quality gate: drop utterances with low alignment score; report kept/dropped per split.
- Output: `annotations/bhole_durations.jsonl` (id, speaker, text, durations).
- Fallback if spike-to-spike timing makes speech sound rushed/slurred: monotonic alignment search inside
  TTS training (still no outside model).

### 4. Bhole-TTS acoustic model (text + speaker → mel)

- 24 kHz audio (LibriTTS-R native), 100-bin mel, hop 256.
- Characters → embedding → Bhole encoder (N=4) → duration predictor → length regulator → Bhole
  decoder (N=6) → Linear → mel. Width d≈176 (≈ 5M); stays ≤ 6M.
- **Speaker table**: one learned 128-d vector per training speaker, fed as `c` to every block and to the
  duration predictor. A speaker list file maps id → LibriTTS speaker, gender, minutes of data.
- Pitch predictor (per character, log-F0 from our own simple autocorrelation estimator) added because
  multi-speaker speech sounds flat without it; energy is optional.
- Losses: L1 mel + duration MSE (log) + pitch MSE. Ground-truth durations/pitch during training,
  predicted at inference; speed control by scaling durations.
- Non-autoregressive, one forward pass per sentence.

### 5. Bhole-Voc vocoder (mel → waveform, all speakers)

- Mel → Conv1d → Bhole blocks (N=6, d=160) → predicts log-magnitude and phase per STFT frame → inverse
  STFT → waveform. Frame-rate network, no upsampling stack — fast on CPU. ≤ 2M params.
- One universal vocoder trained on all LibriTTS-R speakers.
- Losses: multi-resolution STFT + mel L1, adversarial with a small multi-period + multi-resolution
  discriminator (training-only), feature-matching loss.
- Optional short fine-tune on TTS-predicted mels.

### 6. Code and notebooks

```
bhole/
  block.py      Bhole block (RMSNorm/conditional RMSNorm, rotary, windowed attention)
  text.py       character vocabulary, normalisation
  audio.py      mel frontends (16 k STT, 24 k TTS), loading, resampling, pitch estimator
  stt.py        Bhole-STT model, greedy decode, WER/CER
  align.py      Viterbi forced alignment + durations
  tts.py        Bhole-TTS acoustic model + speaker table
  vocoder.py    Bhole-Voc + discriminators
  data.py       manifests, datasets, length-bucketed batches
  cli.py        python -m bhole.cli stt --audio x.wav | tts --text "..." --speaker 42
bhole-stt.ipynb   data → train STT → evaluate → benchmark vs Whisper-tiny / Moonshine-tiny
bhole-tts.ipynb   data → align with STT → train acoustic → train vocoder → synthesize → evaluate
```

Notebook style follows `tail-tts.ipynb`: config cell, numbered cells, resume support, metrics.jsonl,
`benchmark_*.json`. Shipped files: `bhole_stt.pt`, `bhole_tts.pt` (acoustic + vocoder + speaker
list), fp16 weights.

### 7. Evaluation (rules for a fair "beat")

STT:
- Datasets: LibriSpeech test-clean and test-other (never trained on).
- Same text normalisation for every model (lowercase, our character set, numbers spelled out using the
  same rule for all). Whisper/Moonshine outputs pass through it before scoring.
- Report WER, CER, params, file size, CPU RTF (same machine, same threads) for: Bhole-STT,
  `tail-stt` Conformer baseline, Whisper-tiny (and tiny.en), Moonshine-tiny.
- State plainly that the win is in-domain (audiobook speech) and include one out-of-domain check
  (e.g. our own recorded clips) where we will likely lose.

TTS:
- Held-out sentences and held-out utterances from LibriTTS-R test-clean text.
- Round-trip WER: synthesized audio transcribed by **Whisper-tiny** (independent judge — avoids grading
  our TTS with our own STT) and also by Bhole-STT.
- Compare with tiny-voca (`tail-tts.ipynb`) on the same sentences; report params, size, CPU RTF.
- Audio samples for ~8 voices (mixed gender) saved for the portfolio; speaker similarity is listened to,
  not scored (scoring it would need an outside speaker model).

## Calls made by Claude (person can override)

- Name "Bhole", the block's design, conditional RMSNorm for speaker.
- Letters instead of phonemes.
- LibriTTS-R 100+360 h for TTS; LibriSpeech 960 h for STT.
- Sample rates: 16 kHz STT, 24 kHz TTS.
- Size limits: STT ≤ 10M, TTS ≤ 6M + vocoder ≤ 2M.
- Whisper-tiny as the independent judge for TTS round trip (only in evaluation).
- Time split across the 2–3 day budget.

## Left to the builder

- Exact widths/depths within size limits, learning rates, schedules, batch sizes.
- Window size W and dilation set, if experiments show better values.
- Discriminator details, GAN loss weights, pitch estimator details.
- Alignment score threshold.
- Whether to fine-tune the vocoder on predicted mels.
