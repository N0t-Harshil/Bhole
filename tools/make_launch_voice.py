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
    ("01_say", HEART, "Everyone has something to say."),
    ("02_heard", FENRIR, "Not everyone gets heard."),
    ("03_intro", HEART, "Introducing Bhole."),
    ("04_proof", FENRIR, "Every word you are hearing right now is spoken by Bhole."),
    ("05_small", HEART, "It has just five million parameters. Under fourteen megabytes."),
    ("06_holds", FENRIR, "And it holds its own against models hundreds of times larger."),
    ("07_laptop", HEART, "It runs on an ordinary laptop, fifty times faster than real time. Offline."),
    ("08_listens", FENRIR, "And it listens too."),
    ("09a_tagline", HEART, "Bhole. It listens to everyone,"),
    ("09b_tagline", FENRIR, "so everyone can be heard."),
    ("10_cta", FENRIR, "Open source. December twenty third."),
]
NAMES = ["Bhole", "Bholay", "Bho lay"]  # three spellings of the name; pick the one that sounds right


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
