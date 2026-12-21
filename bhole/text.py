"""The STT's 29-symbol character alphabet, text normalisation and number spelling.
(The TTS reads phonemes from its own G2P, bhole/g2p.py.)"""
import re

VOCAB = ["<blank>", " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
BLANK = 0
CHAR2ID = {c: i for i, c in enumerate(VOCAB)}

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = [(10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand")]


def spell_number(n: int) -> str:
    """Integer -> English words, e.g. 1984 -> 'one thousand nine hundred eighty four'."""
    if n < 0:
        return "minus " + spell_number(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + spell_number(rest))
    for value, name in _SCALES:
        if n >= value:
            rest = n % value
            return spell_number(n // value) + " " + name + ("" if rest == 0 else " " + spell_number(rest))
    raise AssertionError("unreachable")


def _spell_match(m: re.Match) -> str:
    whole, frac = m.group(1).replace(",", ""), m.group(2)
    out = spell_number(int(whole))
    if frac:
        out += " point " + " ".join(_ONES[int(d)] for d in frac)
    return f" {out} "


def normalize(text: str) -> str:
    """Lowercase, spell out numbers, keep only a-z, space and in-word apostrophes."""
    text = text.lower().replace("’", "'").replace("‘", "'")
    text = re.sub(r"(\d[\d,]*)(?:\.(\d+))?", _spell_match, text)
    out = []
    for ch in text:
        if ch in CHAR2ID and ch != "<blank>":
            out.append(ch)
        elif ch.isalpha():
            continue  # non-English letters (é, ñ, ...) are dropped
        else:
            out.append(" ")  # punctuation, dashes, symbols separate words
    words = [w.strip("'") for w in "".join(out).split()]
    return " ".join(w for w in words if w)


def encode(text: str) -> list[int]:
    return [CHAR2ID[c] for c in normalize(text)]


def decode(ids) -> str:
    return "".join(VOCAB[i] for i in ids if i != BLANK)
