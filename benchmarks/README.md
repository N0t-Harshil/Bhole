# benchmarks/

How every number in [BENCHMARK.md](../BENCHMARK.md) was measured, and the raw results.

| Script | Measures |
|---|---|
| `lb_tts.py` | Open TTS Leaderboard, stage 1: synthesize the 5 English sets with one BHOLE voice |
| `lb_tts_score.py` | stages 2–3: Qwen3-ASR-1.7B transcripts → WER, UTMOS22 strong → naturalness (the leaderboard's own code) |
| `lb_asr.py` | Open ASR Leaderboard, 8 English sets, the leaderboard's normalizer (`--clm` = built-in language model) |
| `tts_speed.py` | TTS speed and memory, batch 1: RTFx, latency, peak RAM / VRAM |
| `wer_sources.py` | which part of the TTS text front end each misheard word comes from |

```bash
python benchmarks/lb_tts.py --tts weights/tts.pt --voice 0 --name bhole-tts-heart --device cuda
python benchmarks/lb_tts_score.py bhole-tts-heart --device cuda
python benchmarks/lb_asr.py --stt weights/stt.pt --name bhole-stt-lm --clm
python benchmarks/tts_speed.py weights/tts.pt --threads 1 4 8
```

## results/
- `tts/bhole-tts-heart`, `tts/bhole-tts-fenrir`: every sentence's ASR transcript and UTMOS score (no audio).
- `stt/bhole-stt-lm`, `stt/bhole-stt-greedy`: per-set WER, error counts and RTFx (`scores.json`).
- `tts_speed_cpu.json`, `tts_speed_gpu.json`: the speed runs.

## published/
`open_tts_leaderboard_2026-12-22.json`: the same board after its scoring change of 22 Dec 2026 (53 models).
`open_tts_leaderboard_2026-12-18.json`: the hosted Open TTS Leaderboard (results version 18 Dec 2026, English, no
voice cloning, 52 models), both the 5-set headline and the 4-set view, read through the Space's public API.

## _deps/ (not in git, set up to re-run)
The scripts expect, under `benchmarks/_deps/`:
- `open-tts-leaderboard/`, `open_asr_leaderboard/`: clones of the Hugging Face leaderboard repos
- `SpeechMOS/` and `utmos22/utmos22_strong_step7459_v1.pt`: the UTMOS22 strong judge
- `Qwen3-ASR-1.7B-hf/`: the ASR judge (`Qwen/Qwen3-ASR-1.7B-hf`)
- `judge_pkgs/`: Python packages for the judges, kept apart from the main environment
- `data/`: the leaderboards' test sets (`hf-audio/*` datasets, parquet)
