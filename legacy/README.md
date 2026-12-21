# legacy/

BHOLE v1 (November 2026): the first pipeline, kept for reference. Character-based TTS (acoustic model +
separate vocoder, 247 LibriTTS-R voices, aligned with BHOLE-STT) and a 7.4M STT with a word 3-gram LM.
The release models (see [MODEL.md](../MODEL.md)) replaced both.

- `bhole-stt.ipynb`, `bhole-tts.ipynb`: end-to-end notebooks (Kaggle, Colab or local), built by `build_notebooks.py`.
- `run_local.py`, `run_local_tts.py`: run the notebooks on a local PC without Jupyter.
- `retune_lm.py`: re-tune the word LM weights.
