# BHOLE — to do

Release: **23 December 2026**

## Done
- [x] BHOLE TTS (`tts.pt`): one 5M text→waveform model, 2 voices, Open TTS Leaderboard 2.52 % WER / UTMOS 4.44
- [x] BHOLE STT (`stt.pt`): 10.1M + built-in char LM, Open ASR Leaderboard 28.10 % avg WER
- [x] ONNX: `tts_onnx.zip` (runs without PyTorch), `stt.onnx`, `stt_int8.onnx`
- [x] MODEL.md, BENCHMARK.md (published leaderboard numbers next to ours), README credits
- [x] Repo, README with countdown, launch video

## Release (by 23 Dec)
- [ ] Push the code (`gh auth login` first)
- [ ] GitHub Release with the model files: `tts.pt`, `stt.pt`, `tts_onnx.zip`, `stt.onnx`, `stt_int8.onnx`
- [ ] Optional: Hugging Face model repo + Space demo (text → speech, microphone → text)
- [ ] Optional: submit BHOLE TTS to the Open TTS Leaderboard
- [ ] Clean up datasets, Kokoro files and intermediate runs (ask first)

## Share
- [ ] Join Hugging Face Discord: https://discord.com/invite/JfAtkvEtRb (verify Discord email first)
- [ ] Post in r/LocalLLaMA, r/MachineLearning ([P]), Show HN, LAION / EleutherAI Discord
- [ ] LinkedIn post with the launch video
- [ ] Add descriptions and READMEs to the other GitHub repos before posting them

## Later
- [ ] Better reading of numbers, dates, acronyms (Gradium hard sentences: 9.5 % WER)
- [ ] A stronger STT
- [ ] Runs in the browser (onnxruntime-web)
