# recipes/

The exact scripts and configs that built the release models, kept as they were run. They write to `data/`
(datasets) and `runs/` (checkpoints), both outside git. Trainers run as
`python -m bhole.train_tts2 --config recipes/configs/<name>.json` (and `bhole.train_stt`).

## BHOLE TTS (`weights/tts.pt`)
1. `build_g2p.py`: misaki lexicon (hexgrad, Apache-2.0) + train the out-of-vocabulary G2P net.
2. `kokoro_regen.py`, `kokoro_more.py`: generate the teacher speech with Kokoro-82M (hexgrad, Apache-2.0) from
   BHOLE's own phonemes, keeping Kokoro's per-phoneme durations → `data/kokoro2/` (2 voices, 84 h).
3. `f0_pyin.py`: pitch targets (pYIN) for every clip.
4. `configs/tts_stage1.json`: train from scratch (tts3); its step-86k checkpoint, switched to an always-on pulse
   source, starts stage 2.
5. `configs/tts_stage2.json`: 150k steps with the tiny-voca recipe (waveform GAN, EMA) → the release TTS.
6. `bhole.tts2.pack2(...)` packs network + G2P + speakers into one file.

## BHOLE STT (`weights/stt.pt`)
1. `make_stt_sets.py`: the ~500 h main set and a disjoint 50 h human-labelled fine-tune set.
2. `relabel_stt.py`: Qwen3-ASR-1.7B re-transcribes the noisy-label audio (People's Speech, AMI, VoxPopuli; 497 h).
3. `configs/stt_stage1.json`: 5.6M model (12 blocks × 2 loops) on all 1,461 h.
4. `grow_stt.py`: grow it to 22 blocks (new blocks start as identity) → `configs/stt_stage2.json`, 18 h.
5. `configs/stt_finetune.json`: 3 h on the 50 h human set.
6. `train_charlm.py`: train the built-in character language model, tune its weights, save it inside the STT file.
