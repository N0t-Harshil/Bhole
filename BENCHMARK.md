# BHOLE benchmarks

Every number measured on BHOLE so far, plus published numbers for comparison. All BHOLE numbers were measured
locally on one RTX 5070 Laptop (8 GB) / 28-core CPU. Updated 21 Dec 2026.

- **STT**: [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) English short-form,
  8 test sets, scored with the leaderboard's own normalizer (`benchmarks/lb_asr.py`). Lower WER is better.
- **TTS**: [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) English, 5 sets
  (2,241 sentences), run locally with the leaderboard's own code: Qwen3-ASR-1.7B transcripts -> WER,
  UTMOS22-strong -> naturalness (`benchmarks/lb_tts.py`, `benchmarks/lb_tts_score.py`). Plus a quick internal check:
  UTMOS22 on 10 fixed dev sentences per voice (development script, not kept).

## 0. Release models

| Release file (`weights/`) | Development name | What |
|---|---|---|
| `tts.pt` | TTS4 | BHOLE TTS: 4.98M network + 0.83M G2P net + dictionary, fp16, 13.7 MB |
| `tts_onnx.zip` | TTS4 | the same, as 4 ONNX graphs + dictionary (24.9 MB unpacked), runs without PyTorch |
| `stt.pt` | STT5 (`final5`) | BHOLE STT: 10.11M network + 1.00M char LM, fp16, 22.4 MB |
| `stt.onnx`, `stt_int8.onnx` | STT5 | STT network only (40.3 MB fp32 / 13.2 MB int8); beam search + LM stay in Python |

Below, "TTS4" and "STT5" are the release models; other names are earlier runs.

### 0.1 Size against the published TTS models

Size = parameters as the Open TTS Leaderboard lists them, checkpoint = its "Checkpoint Size" column
(18 Dec 2026). WER = headline 5-set average, older scoring (see 2.3).

| Model | Params | Checkpoint | Avg WER % | UTMOS22 |
|---|---|---|---|---|
| ampixa/sanoTTS (heart-nano) | 0.1M | 0.3 MB | 3.48 | 3.89 |
| oddadmix/micro-voca-english | 2.3M | 12 MB | 1.42 | 4.53 |
| drmhse/nano-edge-tts-standalone | 3.3M | 13 MB | 2.31 | 4.46 |
| oddadmix/tiny-voca-english | 4.5M | 21 MB | 1.39 | 4.55 |
| n4ze3m/tiny-voca (F2) | 4.5M | 18 MB | 2.29 | 4.43 |
| **BHOLE TTS (heart)** | **5.0M** (+0.8M G2P) | **13.7 MB** | **2.52** | **4.44** |
| sahilmahendrakar/Paradee-8M | 8M | 8 MB | 2.06 | 4.38 |
| gradium/phonon-13.3m-en | 16M | 40 MB | 1.87 | 4.47 |
| hexgrad/Kokoro-82M | 82M | 327 MB | 1.97 | 4.51 |
| kyutai/pocket-tts | 100M | 236 MB | 3.27 | 4.37 |
| ResembleAI/chatterbox | 800M | 3.2 GB | 3.84 | 4.41 |
| microsoft/VibeVoice-Realtime-0.5B | 1.36B | 2.0 GB | 3.65 | 4.46 |
| Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | 1.92B | 4.5 GB | 3.08 | 4.43 |
| mistralai/Voxtral-4B-TTS | 4.0B | 8.0 GB | 4.22 | 4.28 |

Of the 52 published models, 12 have a lower headline WER *and* fewer than 100M parameters. Only 3 of those
have a smaller checkpoint than BHOLE TTS: Paradee-8M (8 MB), micro-voca (12 MB) and nano-edge-tts (13 MB).

### 0.2 Size against the published STT models (8 sets, average WER %)

| Model | Params | Training audio | Avg WER |
|---|---|---|---|
| **BHOLE STT + char LM** | **10.1M** (+1.0M LM) | 1.5k h | 28.10 |
| Moonshine tiny | 27M | ~200k h | ~12.7 |
| Whisper tiny.en | 38M | 680k h | ~12.8 |
| Whisper base.en | 73M | 680k h | ~10.3 |
| NVIDIA Parakeet TDT 0.6B v2 | 600M | | 6.05 |
| Whisper large-v3 | 1.55B | ~5M h | 7.44 |

BHOLE STT is 2.7× smaller than Moonshine tiny and saw ~0.75 % of its audio; it is also 2.2× less accurate.

### 0.3 ONNX

| Model | Runtime | Size | Quality | Speed (CPU, 4 threads) | Peak RAM |
|---|---|---|---|---|---|
| TTS | PyTorch | 13.7 MB | reference | RTFx 49.4 | 771 MB |
| TTS | ONNX Runtime + NumPy | 24.9 MB (14.5 MB zip) | max sample diff 8e-4 vs PyTorch | RTFx 33.7 | **269 MB** |
| STT network | PyTorch | 22.4 MB (incl. LM) | 18.43 % greedy* | RTFx 92 | |
| STT network | ONNX fp32 | 40.3 MB | 18.43 % greedy* | RTFx 110 | |
| STT network | ONNX int8 | 13.2 MB | 18.48 % greedy* | RTFx 130 | 179 MB |

\* 200 LibriSpeech test-clean clips (every 13th), plain WER on upper-case reference text, not the leaderboard
normalizer. STT RTFx here is the network alone, without decoding. TTS speed: same 348 sentences as 2.4.

Peak RAM above is the whole process. The TTS's ONNX model alone (networks + dictionary, over a Python + ONNX Runtime
baseline of 51 MB, Windows, 3 runs): **114 MB** loaded, 134 MB peak for a 3 s line, 266 MB peak for an 11 s line.

---

## 1. Speech-to-text (STT)

### 1.1 Open ASR Leaderboard sets, WER %

**Greedy CTC decoding (no language model)**

| Model | Params | AMI | Earn22 | Giga | LS clean | LS other | SPGI | TED | VoxPop | **Avg** | RTFx |
|---|---|---|---|---|---|---|---|---|---|---|---|
| STT v1 | 7.39M | 74.78 | 86.71 | 54.79 | 17.58 | 40.68 | 67.18 | 42.72 | 67.43 | **56.48** | 117 (GPU) |
| STT round 1 (`final`) | 5.58M | 48.25 | 66.35 | 47.62 | 23.62 | 40.91 | 49.81 | 34.21 | 36.23 | **43.38** | 161 (GPU) |
| STT round 2 (`final2`) | 5.58M | 45.46 | 63.90 | 45.56 | 21.97 | 38.98 | 46.96 | 32.18 | 33.81 | **41.10** | 169 (GPU) |
| STT4 (`final4`) | 5.58M | 45.06 | 63.63 | 44.36 | 18.85 | 34.97 | 46.24 | 30.85 | 32.51 | 39.56 | 23 (CPU)* |
| **STT5** (`final5`, 22 blocks x 2 loops) | **10.11M** | **42.91** | **59.96** | **42.08** | **16.71** | **32.15** | **43.21** | **28.58** | **29.86** | **36.93** | 49.5 (CPU)* |

**With the built-in character language model (beam search)**

| Model | AMI | Earn22 | Giga | LS clean | LS other | SPGI | TED | VoxPop | **Avg** | RTFx |
|---|---|---|---|---|---|---|---|---|---|---|
| STT v1 + LM | 68.55 | 76.59 | 47.86 | 11.33 | 31.42 | 59.15 | 35.54 | 56.85 | **48.41** | 70 (GPU) |
| STT round 1 + char LM | 38.61 | 51.78 | 37.46 | 13.74 | 29.09 | 36.71 | 24.11 | 24.35 | **31.98** | 73 (GPU) |
| STT round 2 + char LM | 37.06 | 50.01 | 36.14 | 12.91 | 27.86 | 34.78 | 23.13 | 23.03 | **30.62** | 61 (GPU) |
| STT4 + char LM | 36.52 | 49.63 | 35.13 | 11.41 | 25.14 | 34.08 | 22.20 | 22.39 | 29.56 | 45 (CPU)* |
| **STT5 + char LM** | **34.72** | **48.27** | **33.78** | **10.47** | **23.45** | **32.46** | **20.73** | **20.90** | **28.10** | 34.6 (CPU)* |

\* STT4 and STT5 were scored on the CPU (the GPU was training), so their RTFx is not comparable to the GPU rows.
STT5 is STT4 grown from 11 to 22 blocks (copies with zeroed outputs, identical output at init), trained 18 h, then fine-tuned 3 h.

### 1.2 Dev set (LibriSpeech dev-clean)

| Model | Greedy | + char LM | Notes |
|---|---|---|---|
| STT round 2 | 32.64 % | 22.36 % | char LM gamma 0.7, beta 0 |
| STT4 | 30.31 % | 20.94 % | char LM gamma 0.7, beta 0 |
| STT4, 300-clip subset during training | 20.15 % (final) | | first check 24.96 % at step 10k |
| STT5 (10.1M), 300-clip subset | 18.00 % at 140k; 17.04 % after fine-tune | | 21.94 % at 20k; STT4's best was 20.02 % |

### 1.3 Against published models (same 8 sets, average WER %)

| Model | Params | Training audio | Avg WER |
|---|---|---|---|
| Cohere Labs Transcribe (leaderboard #1, Mar 2026) | ~2B | | 5.42 |
| NVIDIA Parakeet TDT 0.6B v2 | 600M | | 6.05 |
| OpenAI Whisper large-v3 | 1.55B | ~5M h | 7.44 |
| Whisper base.en | 73M | 680k h | ~10.3 |
| Moonshine tiny | 27M | ~200k h | ~12.7 |
| Whisper tiny.en | 38M | 680k h | ~12.8 |
| **BHOLE STT5 + char LM** | **10.11M** | **1.4k h** | **28.10** |
| BHOLE STT5, greedy | 10.11M | 1.4k h | 36.93 |
| BHOLE STT4 + char LM | 5.58M | 1.4k h | 29.56 |

Sources: leaderboard paper arXiv 2510.06961 v4 (snapshot 27 Mar 2026, Table 3) for the large models. The small-model
averages (~) are from the Moonshine paper / model cards and still need checking against the live table, whose
results file needs a login.

---

## 2. Text-to-speech (TTS)

### 2.1 Internal check: UTMOS22 on 10 dev sentences per voice (higher is better)

| Model | Params | Voices | Score per voice | **Avg** |
|---|---|---|---|---|
| Kokoro-82M (teacher) audio | 82M | | | 4.46 - 4.49 |
| Kokoro-82M audio, our 94 dev clips | 82M | 2 | heart 4.51 / fenrir 4.46 | 4.48 |
| tiny-voca-english (same sentences) | 4.54M | 4 | 4.55 / 4.23 / 4.41 / 4.44 | **4.41** |
| TTS2, step 200k | | 4 | | 3.69 |
| TTS2 + true durations and prosody | | 4 | | 3.70 |
| Head oracle (head params fitted to Kokoro audio) | | | | 3.52 |
| tts3, best (64k) | 4.96M | 2 | heart 3.92 / fenrir 3.55 | 3.74 |
| tts3, 86k (stopped) | 4.96M | 2 | 3.91 / 3.49 | 3.70 |
| **TTS4, 150k (final), 4 loops** | **4.96M** | 2 | **4.44 / 4.25** | **4.34** |

| TTS5 (TTS4 + 120k steps on 71 h Kokoro data), 120k | 4.96M | 2 | 4.42 / 4.19 | 4.30 |
| TTS5, average of 112k-120k checkpoints | 4.96M | 2 | 4.43 / 4.24 | 4.33 |

TTS4 over training (4 decoder loops): 18k 4.23, 40k 4.25, 74k 4.26, 106k 4.31, 150k 4.34.
TTS5 over training: 58k 4.28, 80k 4.34, 112k 4.29, 120k 4.30; checkpoint average 4.33.

**TTS4 by number of decoder loops (adaptive depth, same weights)**

| Step | 1 loop | 2 loops | 3 loops | 4 loops |
|---|---|---|---|---|
| 74k | 4.31 | 4.32 | 4.30 | 4.26 |
| 106k | 4.25 | 4.28 | | 4.31 |
| 150k | 4.25 | 4.33 | 4.31 | **4.34** |

With 10 sentences, differences of about 0.03 are noise. 2 loops is within noise of 4 at half the decoder compute.

### 2.2 Open TTS Leaderboard sets (local run)

**WER (4 sets)** is the mean over Seed-TTS, CV3, MiniMax and ZTTS2, leaving out Gradium hard sentences. **WER (5 sets)**
includes them and is the basis of the hosted leaderboard's headline average (see 2.3).

| Model | Voice | WER (4 sets) % | WER (5 sets) % | UTMOS22 |
|---|---|---|---|---|
| TTS v2A (247 voices) | v106 | 3.22 | 6.29 | 1.993 |
| TTS v2A + verbalizer | v106 | 3.07 | 5.19 | 1.978 |
| TTS v2B + verbalizer | v106 | 2.97 | 5.11 | 2.459 |
| Round 3 one-model TTS (`one3`) | | 2.09 | 4.26 | 3.134 |
| Two-model TTS on Kokoro heart | heart | 1.83 | 4.13 | 3.526 |
| **TTS4** | heart | **0.78** | 2.52 | **4.436** |
| **TTS4** | fenrir | **0.80** | 2.60 | **4.214** |
| TTS5 (checkpoint average) | heart | 0.78 | 2.59 | 4.436 |
| TTS5 (checkpoint average) | fenrir | 0.84 | 2.62 | 4.173 |

TTS5 (more Kokoro data, 120k more steps) ties TTS4 on heart and is worse on fenrir, so **TTS4 is the release TTS**.

**TTS4 per set** (WER % / UTMOS22), CPU RTFx about 23:

| Set | Clips | heart | fenrir |
|---|---|---|---|
| Seed-TTS eval | 1088 | 0.89 / 4.435 | 0.84 / 4.244 |
| CV3 eval | 500 | 1.18 / 4.433 | 1.14 / 4.192 |
| MiniMax eval | 100 | 0.32 / 4.443 | 0.37 / 4.232 |
| ZTTS2 mini (clean) | 53 | 0.74 / 4.428 | 0.83 / 4.121 |
| Gradium hard sentences | 500 | 9.48 / 4.441 | 9.80 / 4.282 |
| **All 5** | 2241 | **2.52 / 4.436** | **2.60 / 4.214** |
| 4 sets without Gradium | 1741 | 0.78 | 0.80 |

### 2.3 BHOLE TTS next to the published Open TTS Leaderboard

**Official result, 23 Dec 2026** ([huggingface/open-tts-leaderboard#103](https://github.com/huggingface/open-tts-leaderboard/pull/103)).
The maintainers ran the ONNX build, heart voice, on HF Jobs. On the results version of 22 Dec 2026 (53 models, saved in
`benchmarks/published/open_tts_leaderboard_2026-12-22.json`) its 1.61 % would be **5th of 54**. The board does not list BHOLE yet.

| Set | WER %, our run | WER %, official | RTFx, official (4 threads, H200 host CPU) | UTMOS22, official |
|---|---|---|---|---|
| Seed-TTS eval | 0.89 | 0.88 | 38.09 | 4.433 |
| CV3 eval | 1.18 | 1.17 | 20.27 | 4.435 |
| MiniMax eval | 0.32 | 0.32 | 23.76 | 4.448 |
| ZTTS2 mini (clean) | 0.74 | 0.83 | 17.89 | 4.432 |
| Gradium hard sentences | 9.48 | 4.83 | 29.33 | 4.440 |
| **All 5** | **2.52** | **1.61** | **27.45** | **4.438** |

Gradium moved because the board changed its scoring on 22 Dec: a date, amount, code or time now counts as correct in
any of its valid readings. Every model was rescored, so **the numbers below and in 0.1, 2.2 and Appendix A use the
older scoring and must not be compared with the current board.**

#### Our own run, before the scoring change

Published numbers: [Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard), results
version 18 Dec 2026, English, no voice cloning, 52 models (read 21 Dec 2026 through the Space's public API; saved in
`benchmarks/published/open_tts_leaderboard_2026-12-18.json`). BHOLE numbers are our own local run of the leaderboard's code on the same
2,241 sentences with the same judges (Qwen3-ASR-1.7B for WER, UTMOS22). BHOLE was not on the hosted board then.

**The headline average includes Gradium hard sentences.** The Space says: "averaged over Seed-TTS, CV3-Eval,
MiniMax, ZTTS2-Mini-clean, Gradium-hard". Our earlier note assumed a 4-set average; that was wrong for the current
board. Both views are below. Average WER = mean of the per-set WERs.

**Headline (5 sets, with Gradium hard sentences)**

| Rank | Model | Params | Avg WER % | UTMOS22 |
|---|---|---|---|---|
| 1 | oddadmix/tiny-voca-english | 4.5M | 1.39 | 4.55 |
| 2 | oddadmix/micro-voca-english | 2.3M | 1.42 | 4.53 |
| 3 | gradium/phonon-31m-en | 41M | 1.78 | 4.45 |
| 4 | software-mansion/Reverb-TTS | 297M | 1.79 | 4.46 |
| 8 | hexgrad/Kokoro-82M (our teacher) | 82M | 1.97 | 4.51 |
| 9 | sahilmahendrakar/Paradee-8M-v1.3 | 8M | 2.06 | 4.38 |
| 11 | n4ze3m/tiny-voca (M2) | 4.5M | 2.25 | 4.35 |
| 12 | n4ze3m/tiny-voca (F2) | 4.5M | 2.29 | 4.43 |
| 13 | drmhse/nano-edge-tts-standalone | 3.3M | 2.31 | 4.46 |
| 14 | maya-research/maya2-native | 2.03B | 2.35 | 4.13 |
| **(15)** | **BHOLE TTS4, heart** | **5.0M** | **2.52** | **4.44** |
| **(16)** | **BHOLE TTS4, fenrir** | **5.0M** | **2.60** | **4.21** |
| 15 | karlhajal/neural-concat-tts | 20M | 2.67 | 4.17 |
| 21 | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | 1.92B | 3.08 | 4.43 |
| 23 | kyutai/pocket-tts | 100M | 3.27 | 4.37 |
| 29 | microsoft/VibeVoice-Realtime-0.5B | 1.36B | 3.65 | 4.46 |
| 35 | FunAudioLLM/Fun-CosyVoice3-0.5B (RL) | 110M | 3.81 | 4.31 |
| 38 | ResembleAI/chatterbox | 800M | 3.84 | 4.41 |
| 43 | mistralai/Voxtral-4B-TTS | 4.0B | 4.22 | 4.28 |
| 49 | microsoft/speecht5_tts | 140M | 7.98 | 4.22 |
| 51 | nvidia/magpie_tts_multilingual_357m | 310M | 8.56 | 4.46 |

**4 sets (without Gradium hard sentences)**

| Rank | Model | Params | Avg WER % | UTMOS22 |
|---|---|---|---|---|
| 1 | oddadmix/tiny-voca-english | 4.5M | 0.62 | 4.55 |
| 2 | hexgrad/Kokoro-82M (our teacher) | 82M | 0.64 | 4.51 |
| 4 | sahilmahendrakar/Paradee-8M-v1.3 | 8M | 0.67 | 4.38 |
| 7 | kyutai/pocket-tts | 100M | 0.71 | 4.37 |
| 10 | n4ze3m/tiny-voca (F2) | 4.5M | 0.73 | 4.43 |
| 11 | FunAudioLLM/Fun-CosyVoice3-0.5B (RL) | 110M | 0.73 | 4.27 |
| 12 | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | 1.92B | 0.75 | 4.43 |
| 14 | n4ze3m/tiny-voca (M2) | 4.5M | 0.76 | 4.35 |
| 16 | gradium/phonon-13.3m-en | 16M | 0.78 | 4.48 |
| **(16)** | **BHOLE TTS4, heart** | **5.0M** | **0.78** | **4.44** |
| 17 | software-mansion/Reverb-TTS | 297M | 0.79 | 4.46 |
| **(19)** | **BHOLE TTS4, fenrir** | **5.0M** | **0.80** | **4.21** |
| 27 | ResembleAI/chatterbox | 800M | 0.98 | 4.40 |
| 31 | microsoft/VibeVoice-Realtime-0.5B | 1.36B | 1.03 | 4.46 |
| 41 | mistralai/Voxtral-4B-TTS | 4.0B | 1.58 | 4.29 |

Params are the board's own "Size" column. Ranks in brackets are BHOLE's place in the combined
list of 52 hosted models plus our two voices (full list in Appendix A); the board itself ranks only hosted runs. RTFx on the board is mostly an H200 GPU (some CPU, marked there), so it is not
comparable with our laptop numbers below.

What it says:
- On ordinary sentences (4 sets) BHOLE heart is 0.78 % WER: level with phonon-13.3m and Reverb-TTS, ahead of
  Chatterbox (0.98), VibeVoice-Realtime (1.03) and Voxtral-4B (1.58), and 0.14 behind Kokoro, its 16x larger teacher.
- UTMOS 4.44 (heart) is within 0.07 of Kokoro (4.51) and above Paradee, Pocket-TTS, CosyVoice3 and Chatterbox.
- The gap to the top is the Gradium hard sentences (numbers, dates, acronyms, codes): BHOLE 9.5 % there, against
  about 4.5 % for tiny-voca-english. That is the text front end, not the voice.

### 2.4 Size and speed

| Model | Params | File | CPU speed |
|---|---|---|---|
| TTS4 = `tts.pt` (fp16, network + G2P + dictionary) | 4.98M + 0.83M G2P | 13.7 MB | see below |
| Earlier two-model TTS (acoustic + vocoder) | 5.47M + 1.66M | 14.4 MB | RTF 0.019 - 0.09 |

**TTS4 speed, batch size 1** (`benchmarks/tts_speed.py`; 348 sentences, every 5th of the 4 sets, 1,729 s of audio; first 3
discarded as warm-up). BHOLE does not stream, so time to first audio = full generation time of the sentence.

| Device | RTFx | TTFA median | TTFA p95 | Peak memory |
|---|---|---|---|---|
| CPU, 1 thread | 22.2 | 188 ms | 513 ms | 713 MB RSS |
| CPU, 4 threads | 49.4 | 90 ms | 192 ms | 771 MB RSS |
| CPU, 8 threads | 53.1 | 87 ms | 151 ms | 805 MB RSS |
| GPU (RTX 5070 Laptop) | 65.2 | 73 ms | 103 ms | 102 MB VRAM |

CPU: laptop, 28 logical cores. RSS includes the Python + PyTorch runtime.

## Appendix A. Full Open TTS Leaderboard with BHOLE ranked in

All 52 hosted models (results version 18 Dec 2026, English, no voice cloning), with the two BHOLE voices inserted
where their WER would place them. With BHOLE added the list has 54 entries; the rank column is the rank in that
combined list (ties share a rank). RTFx is as published (mostly H200 GPU, some CPU); BHOLE RTFx is our laptop, 1 CPU thread.

### A.1 Headline: 5 sets, with Gradium hard sentences

| Rank | Model | Size | Avg WER % | UTMOS22 | RTFx |
|---|---|---|---|---|---|
| 1 | oddadmix/tiny-voca-english | 4.5M | 1.39 | 4.55 | 54.19 |
| 2 | oddadmix/micro-voca-english | 2.3M | 1.42 | 4.53 | 65.48 |
| 3 | gradium/phonon-31m-en | 41M | 1.78 | 4.45 | 4.7 |
| 4 | software-mansion/Reverb-TTS | 297M | 1.79 | 4.46 | 200.23 |
| 5 | gradium/phonon-13.3m-en | 16M | 1.87 | 4.47 | 7.44 |
| 6 | ConwayResearch/Underdog-Woof | 38M | 1.88 | 4.45 | 13.47 |
| 7 | gradium/phonon-40m-en | 50M | 1.94 | 4.45 | 4.28 |
| 8 | hexgrad/Kokoro-82M | 80M | 1.97 | 4.51 | 73.29 |
| 9 | sahilmahendrakar/Paradee-8M-v1.3 | 8.0M | 2.06 | 4.38 | 49.43 |
| 10 | gradium/phonon-6.8m-en | 9.5M | 2.17 | 4.46 | 7.87 |
| 11 | n4ze3m/tiny-voca (M2) | 4.5M | 2.25 | 4.35 | 51.08 |
| 12 | n4ze3m/tiny-voca (F2) | 4.5M | 2.29 | 4.43 | 56.28 |
| 13 | drmhse/nano-edge-tts-standalone | 3.3M | 2.31 | 4.46 | 747.5 |
| 14 | maya-research/maya2-native | 2.03B | 2.35 | 4.13 | 99.48 |
| **15** | **BHOLE TTS4, heart** | 5.0M | **2.52** | 4.44 | 22.2 |
| **16** | **BHOLE TTS4, fenrir** | 5.0M | **2.60** | 4.21 | 22.2 |
| 17 | karlhajal/neural-concat-tts | 20M | 2.67 | 4.17 | 16.96 |
| 18 | Zyphra/ZONOS3-Mini | 800M | 2.86 | 4.35 | 65.47 |
| 19 | lion-ai/wilga | 6.0M | 2.91 | 4.25 | 38.46 |
| 20 | IndexTeam/IndexTTS-2.5 | 1.67B | 2.93 | 3.93 | 2.34 |
| 21 | spybyscript/scyllasband | 160M | 3.01 | 4.34 | 106.98 |
| 22 | jordand/echo-tts-base | 2.80B | 3.05 | 4.28 | 4.47 |
| 23 | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | 1.92B | 3.08 | 4.43 | 12.82 |
| 24 | BreezeBlue/Breeze-TTS-2 | 3.47B | 3.09 | 3.92 | 3.29 |
| 25 | kyutai/pocket-tts | 100M | 3.27 | 4.37 | 9.32 |
| 26 | inclusionAI/Ming-3.0-tts-0.5B | 1.48B | 3.29 | 4.30 | 1.15 |
| 27 | owensong/Inflect-Mini-v3 | 34M | 3.37 | 4.46 | 48.37 |
| 28 | bosonai/higgs-tts-3-4b | 4.65B | 3.44 | 4.43 | 60.92 |
| 29 | ampixa/sanoTTS (heart) | 2.3M | 3.47 | 3.31 | 130.83 |
| 30 | ampixa/sanoTTS (heart-nano) | 0.1M | 3.48 | 3.89 | 171.17 |
| 31 | microsoft/VibeVoice-Realtime-0.5B | 1.36B | 3.65 | 4.46 | 2.68 |
| 32 | fishaudio/drama-3 | 35.00B | 3.67 | 4.44 | 21.66 |
| 33 | WhissleAI/steer-tts-edge | 16M | 3.69 | 4.32 | 95.95 |
| 34 | Supertone/supertonic-3 | 100M | 3.73 | 4.45 | 51.52 |
| 35 | Edge0/Audio8-TTS-Realistic-0.6b | 940M | 3.74 | 4.44 | 10.88 |
| 36 | WhissleAI/steer-tts | 41M | 3.75 | 4.41 | 47.85 |
| 37 | FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (RL) | 110M | 3.81 | 4.31 | 2.78 |
| 38 | gradium/phonon-4.5m-en-9voices | 7.2M | 3.83 | 4.46 | 7.92 |
| 39 | pujan888/kaji-tts | 1.2M | 3.84 | 3.25 | 90.7 |
| 39 | ResembleAI/chatterbox (ChatterboxTTS) | 800M | 3.84 | 4.41 | 2.18 |
| 41 | Firoj112/pawp-tts-1.5m | 1.5M | 3.90 | 2.89 | 129.59 |
| 42 | TEQUILA123/suxin-light | 29M | 4.03 | 3.94 | 70.83 |
| 43 | OpenMOSS-Team/MOSS-TTS | 8.49B | 4.05 | 4.27 | 6.08 |
| 44 | k2-fsa/OmniVoice | 810M | 4.07 | 4.31 | 40.09 |
| 45 | mistralai/Voxtral-4B-TTS-2603 | 4.00B | 4.22 | 4.28 | 46.62 |
| 46 | empero-ai/PiVo-1.4M | 1.4M | 4.89 | 4.33 | 11.31 |
| 47 | tencent/AuK | 1.53B | 5.10 | 4.08 | 6.24 |
| 48 | openbmb/VoxCPM2 | 2.38B | 5.51 | 3.93 | 1.84 |
| 49 | facebook/seamless-m4t-v2-large | 1.67B | 5.66 | 3.97 | 155.84 |
| 50 | LiquidAI/LFM3-Audio-2B | 2.05B | 5.76 | 4.45 | 14.8 |
| 51 | microsoft/speecht5_tts | 140M | 7.98 | 4.22 | 113.48 |
| 52 | vibevoice/VibeVoice-1.5B-hf | 2.70B | 8.32 | 3.37 | 22.57 |
| 53 | nvidia/magpie_tts_multilingual_357m | 310M | 8.56 | 4.46 | 12.01 |
| 54 | naklecha/caramel-2 | 1.10B | 11.35 | 3.84 | 2.51 |

### A.2 4 sets, without Gradium hard sentences

| Rank | Model | Size | Avg WER % | UTMOS22 | RTFx |
|---|---|---|---|---|---|
| 1 | oddadmix/tiny-voca-english | 4.5M | 0.62 | 4.55 | 48.12 |
| 2 | hexgrad/Kokoro-82M | 80M | 0.64 | 4.51 | 78.5 |
| 3 | drmhse/nano-edge-tts-standalone | 3.3M | 0.67 | 4.46 | 764.23 |
| 3 | sahilmahendrakar/Paradee-8M-v1.3 | 8.0M | 0.67 | 4.38 | 53.56 |
| 5 | inclusionAI/Ming-3.0-tts-0.5B | 1.48B | 0.70 | 4.28 | 1.16 |
| 5 | oddadmix/micro-voca-english | 2.3M | 0.70 | 4.54 | 60.42 |
| 7 | kyutai/pocket-tts | 100M | 0.71 | 4.37 | 9.27 |
| 7 | gradium/phonon-40m-en | 50M | 0.71 | 4.45 | 4.08 |
| 9 | Edge0/Audio8-TTS-Realistic-0.6b | 940M | 0.72 | 4.45 | 11.08 |
| 10 | n4ze3m/tiny-voca (F2) | 4.5M | 0.73 | 4.43 | 53.87 |
| 10 | FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (RL) | 110M | 0.73 | 4.27 | 2.84 |
| 12 | Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice | 1.92B | 0.75 | 4.43 | 13.01 |
| 13 | gradium/phonon-31m-en | 41M | 0.76 | 4.46 | 4.64 |
| 13 | n4ze3m/tiny-voca (M2) | 4.5M | 0.76 | 4.35 | 51.03 |
| 15 | owensong/Inflect-Mini-v3 | 34M | 0.77 | 4.50 | 49.81 |
| 16 | gradium/phonon-13.3m-en | 16M | 0.78 | 4.48 | 7.52 |
| **16** | **BHOLE TTS4, heart** | 5.0M | **0.78** | 4.44 | 22.2 |
| 18 | software-mansion/Reverb-TTS | 297M | 0.79 | 4.46 | 213.68 |
| **19** | **BHOLE TTS4, fenrir** | 5.0M | **0.80** | 4.21 | 22.2 |
| 20 | jordand/echo-tts-base | 2.80B | 0.81 | 4.29 | 4.94 |
| 21 | Supertone/supertonic-3 | 100M | 0.82 | 4.45 | 54.79 |
| 22 | k2-fsa/OmniVoice | 810M | 0.86 | 4.38 | 40.09 |
| 23 | empero-ai/PiVo-1.4M | 1.4M | 0.88 | 4.33 | 11.43 |
| 23 | gradium/phonon-6.8m-en | 9.5M | 0.88 | 4.46 | 8.03 |
| 25 | Zyphra/ZONOS3-Mini | 800M | 0.91 | 4.37 | 71.28 |
| 26 | spybyscript/scyllasband | 160M | 0.93 | 4.34 | 115.11 |
| 26 | ampixa/sanoTTS (heart) | 2.3M | 0.93 | 3.26 | 130.64 |
| 26 | ampixa/sanoTTS (heart-nano) | 0.1M | 0.93 | 3.88 | 173.14 |
| 29 | ResembleAI/chatterbox (ChatterboxTTS) | 800M | 0.98 | 4.40 | 2.25 |
| 30 | lion-ai/wilga | 6.0M | 0.99 | 4.24 | 37 |
| 31 | WhissleAI/steer-tts | 41M | 1.00 | 4.40 | 52.91 |
| 32 | maya-research/maya2-native | 2.03B | 1.03 | 4.15 | 100.74 |
| 32 | microsoft/VibeVoice-Realtime-0.5B | 1.36B | 1.03 | 4.46 | 2.73 |
| 34 | WhissleAI/steer-tts-edge | 16M | 1.06 | 4.32 | 105.88 |
| 35 | BreezeBlue/Breeze-TTS-2 | 3.47B | 1.08 | 3.95 | 3.31 |
| 36 | LiquidAI/LFM3-Audio-2B | 2.05B | 1.11 | 4.46 | 14.42 |
| 37 | ConwayResearch/Underdog-Woof | 38M | 1.12 | 4.46 | 12.72 |
| 38 | IndexTeam/IndexTTS-2.5 | 1.67B | 1.29 | 3.82 | 2.37 |
| 39 | tencent/AuK | 1.53B | 1.33 | 4.00 | 6.4 |
| 40 | facebook/seamless-m4t-v2-large | 1.67B | 1.36 | 3.98 | 163.29 |
| 41 | karlhajal/neural-concat-tts | 20M | 1.41 | 4.16 | 17.28 |
| 42 | pujan888/kaji-tts | 1.2M | 1.49 | 3.21 | 91.94 |
| 43 | mistralai/Voxtral-4B-TTS-2603 | 4.00B | 1.58 | 4.29 | 48.32 |
| 44 | nvidia/magpie_tts_multilingual_357m | 310M | 1.65 | 4.47 | 11.66 |
| 45 | TEQUILA123/suxin-light | 29M | 1.67 | 3.92 | 71.82 |
| 46 | fishaudio/drama-3 | 35.00B | 1.70 | 4.44 | 22.7 |
| 47 | microsoft/speecht5_tts | 140M | 1.77 | 4.26 | 111.29 |
| 48 | Firoj112/pawp-tts-1.5m | 1.5M | 1.80 | 2.83 | 119.4 |
| 49 | OpenMOSS-Team/MOSS-TTS | 8.49B | 1.86 | 4.27 | 3.09 |
| 50 | gradium/phonon-4.5m-en-9voices | 7.2M | 1.99 | 4.46 | 8.09 |
| 51 | openbmb/VoxCPM2 | 2.38B | 2.25 | 3.94 | 1.85 |
| 52 | bosonai/higgs-tts-3-4b | 4.65B | 2.33 | 4.41 | 61.19 |
| 53 | naklecha/caramel-2 | 1.10B | 3.60 | 3.88 | 2.57 |
| 54 | vibevoice/VibeVoice-1.5B-hf | 2.70B | 3.64 | 3.43 | 22.84 |
