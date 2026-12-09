# BHOLE — to do

Release: **23 December 2026**

## Done
- [x] BHOLE-STT trained: 12.3% WER / 4.6% CER on LibriSpeech test-clean
- [x] STT int8 ONNX export: 8.7 MB, 105× real time on CPU
- [x] TTS alignment with BHOLE-STT (27,968 clips, 247 speakers)
- [x] TTS acoustic model trained on CPU (step 26,601, finished 9 Dec)
- [x] Vocoder pre-GAN phase (20,000 steps)
- [x] `bhole_tts.pt` packed (14.4 MB, 11–50× real time on CPU)
- [x] Repo, README with countdown, launch video

## Next: GPU (Kaggle or RTX 5070)
- [ ] Re-download LibriTTS-R train-clean-100 (deleted after CPU training)
- [ ] Vocoder GAN phase: resume `runs/bhole_voc` with `VOC.update(steps=..., fit_to_budget=False)`
- [ ] Re-pack `bhole_tts.pt` with the GAN vocoder
- [ ] Listening test again (TTS → BHOLE-STT). Now: 43.7% WER on the 6-clip test; the goal is to beat it clearly
- [ ] Listen to the samples yourself (naturalness, metallic sound)
- [ ] Optional: STT stage 3 on all 960 h
- [ ] Optional, only if retraining the acoustic model: add dropout to the pitch predictor (it overfits)

## Release (by 23 Dec)
- [ ] Export TTS to ONNX
- [ ] Upload models to Hugging Face with a model card (`bhole_stt.pt`, `bhole_lm.npz`, `bhole_tts.pt`, ONNX files)
- [ ] Hugging Face Space demo: text → speech and microphone → text
- [ ] GitHub Release with the model files
- [ ] Update README: TTS results, roadmap ticks
- [ ] Decide: open source or not

## Share
- [ ] Join Hugging Face Discord: https://discord.com/invite/JfAtkvEtRb (verify Discord email first)
- [ ] Post in r/LocalLLaMA, r/MachineLearning ([P]), Show HN, LAION / EleutherAI Discord
- [ ] LinkedIn post with the launch video
- [ ] Add descriptions and READMEs to the other GitHub repos before posting them

## Later
- [ ] Runs in the browser (onnxruntime-web)
