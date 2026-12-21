# Contributing to BHOLE

Thanks for helping. BHOLE is small on purpose: two tiny speech models and the code that trains them.

## Reporting a problem
Open an issue with the **Bug report** template. Please include the command you ran, the full error, your OS,
Python and PyTorch versions, and (for TTS) the exact text you fed it.

## Suggesting a change
Open an issue with the **Feature request** template first, so we can agree on it before you write code.
Areas where help is most welcome:
- reading numbers, dates, acronyms and codes aloud (the TTS's weakest spot: `bhole/verbalize.py`, `bhole/g2p.py`)
- the STT's accuracy
- running in the browser (onnxruntime-web)

## Pull requests
1. Fork, branch from `main`, keep the change focused.
2. Set up: `pip install -r requirements.txt`, put the model files in `weights/` (see `weights/README.md`).
3. Run the tests: `python -m pytest`. Add a test for new behaviour.
4. If your change affects quality or speed, say how you measured it (`benchmarks/`), with numbers before and after.
5. Never commit model files (`*.pt`, `*.onnx`, `*.zip`), datasets, audio or secrets.

Style: plain Python, the existing layout (`bhole/` package, `tools/`, `benchmarks/`, `recipes/`), short docstrings
that say what a function does and why.

By contributing you agree that your contribution is licensed under the Apache License 2.0 (see `LICENSE`).
