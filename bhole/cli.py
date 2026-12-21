"""Command line:
    python -m bhole.cli stt --model weights/stt.pt --audio a.wav [b.wav ...] [--greedy]
    python -m bhole.cli tts --model weights/tts.pt --text "Hello there" --speaker 0 --out hello.wav [--speed 1.0]
    python -m bhole.cli speakers --model weights/tts.pt
    python -m bhole.cli pack --acoustic A.pt --vocoder V.pt --speakers speakers.json --out old_tts.pt  (old two-model TTS)
"""
import argparse
import sys

import torch


def main(argv=None):
    p = argparse.ArgumentParser(prog="bhole")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stt"); s.add_argument("--model", required=True); s.add_argument("--audio", nargs="+", required=True)
    s.add_argument("--lm", default=None, help="old word language model (.npz); default: the model's built-in char LM")
    s.add_argument("--greedy", action="store_true", help="no language model: fastest, less accurate")
    s.add_argument("--beam", type=int, default=16)
    t = sub.add_parser("tts"); t.add_argument("--model", required=True); t.add_argument("--text", required=True)
    t.add_argument("--speaker", type=int, default=0, help="0 = heart (female), 1 = fenrir (male)"); t.add_argument("--out", required=True)
    t.add_argument("--speed", type=float, default=1.0)
    k = sub.add_parser("speakers"); k.add_argument("--model", required=True)
    a = sub.add_parser("pack")
    for name in ("acoustic", "vocoder", "speakers", "out"):
        a.add_argument(f"--{name}", required=True)
    for sp in (s, t, k):
        sp.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    if args.cmd == "stt":
        from .stt import load_stt, transcribe
        model, fe = load_stt(args.model, args.device)
        decoder = None
        if not args.greedy and not args.lm:
            from .stt import load_decoder
            decoder = load_decoder(args.model, beam=args.beam)
        if args.lm and not args.greedy:
            from .lm import BeamDecoder, WordLM
            decoder = BeamDecoder(WordLM.load(args.lm), beam=args.beam)
        for path in args.audio:
            print(f"{path}\t{transcribe(model, fe, path, args.device, decoder=decoder)}")
    elif args.cmd == "tts":
        import soundfile as sf
        from .audio import TTS_SR
        from .tts import load_tts, speak
        ac, voc, _ = load_tts(args.model, args.device)
        try:
            wav = speak(ac, voc, args.text, args.speaker, args.speed, args.device)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            sys.exit(2)
        sf.write(args.out, wav.numpy(), TTS_SR)
        print(f"wrote {args.out} ({wav.numel() / TTS_SR:.2f}s, speaker {args.speaker})")
    elif args.cmd == "speakers":
        from .tts import load_tts
        for sp in load_tts(args.model)[2]:
            mins = f"  {sp['minutes']:7.1f} min" if "minutes" in sp else ""
            print(f"{sp['id']:5d}  {sp['name']:>12}{mins}")
    elif args.cmd == "pack":
        from .tts import pack
        pack(args.acoustic, args.vocoder, args.speakers, args.out)
        print(f"packed -> {args.out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
