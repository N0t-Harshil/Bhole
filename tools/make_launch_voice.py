"""Speak every line of the launch video with BHOLE TTS (unedited output, so the video can say so).

    python tools/make_launch_voice.py            # writes launch_voice/*.wav, then zip that folder and send it
Each line is spoken in its assigned voice and also in the other one, so either can be picked in the edit.
"Bhole" is spoken with three spellings, because the G2P net may guess the name differently."""
import pathlib
import subprocess
import sys

MODEL = "weights/tts.pt"
OUT = pathlib.Path("launch_voice")
HEART, FENRIR = 0, 1
LINES = [  # (id, voice, text)
    ("01_hook", HEART, "Every word in this video is spoken by one tiny model."),
    ("02_name", FENRIR, "This is Bhole."),
    ("03_small", HEART, "Five million parameters. Under fourteen megabytes."),
    ("04_rank", FENRIR, "Fifteenth out of fifty three on the Open T T S Leaderboard tests."),
    ("05_bigger", HEART, "Ahead of models eight hundred times its size."),
    ("06_teacher", FENRIR, "Nearly as natural as its teacher. Sixteen times smaller."),
    ("07_laptop", HEART, "Almost fifty times faster than real time. On a laptop. Offline."),
    ("08_listens", FENRIR, "And it listens, too."),
    ("09_tagline", HEART, "Small model. Big voice."),
    ("10_cta", FENRIR, "Bhole. Open source. December twenty third."),
]
# The G2P reads "Bhole" as "bowl" (b'Ol); "Bholay" gives b'OlA, close to the Hindi bho-lay. "Bolay" is a spare.
NAMES = ["Bholay", "Bolay"]


def say(text, voice, out):
    subprocess.run([sys.executable, "-m", "bhole.cli", "tts", "--model", MODEL, "--text", text,
                    "--speaker", str(voice), "--out", str(out)], check=True)


def main():
    OUT.mkdir(exist_ok=True)
    for lid, voice, text in LINES:
        for v, tag in ((voice, "main"), (1 - voice, "alt")):
            spellings = NAMES if "Bhole" in text else ["Bhole"]
            for i, name in enumerate(spellings):
                suffix = f"_n{i}" if len(spellings) > 1 else ""
                say(text.replace("Bhole", name), v, OUT / f"{lid}_{tag}_{'heart' if v == HEART else 'fenrir'}{suffix}.wav")
    (OUT / "lines.txt").write_text("\n".join(f"{l}\t{v}\t{t}" for l, v, t in LINES), encoding="utf-8")
    print(f"done: {len(list(OUT.glob('*.wav')))} clips in {OUT}/ - zip this folder and send it")


if __name__ == "__main__":
    main()
