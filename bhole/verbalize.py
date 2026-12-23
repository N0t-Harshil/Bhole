"""Written English -> the words a person would say: money, temperatures, percents, units, dates, times, ordinals,
phone numbers, codes, versions, ranges, symbols, abbreviations, e-mails and URLs. Rules only, no parameters.
TTS runs this before text.normalize(); without it "-3.5°C" became "three point five c"."""
import re

from .text import spell_number

_ORD_SPECIAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
                "nine": "ninth", "twelve": "twelfth"}
MONTHS = "january february march april may june july august september october november december".split()
_MON = {m[:3]: m for m in MONTHS} | {"sept": "september"}
LETTERS = dict(zip("abcdefghijklmnopqrstuvwxyz",
                   "ay bee see dee ee eff jee aitch eye jay kay el em en oh pee cue ar ess tee you vee "
                   "double-you ex why zed".split()))
DIGITS = "zero one two three four five six seven eight nine".split()
CURRENCY = {"$": ("dollar", "dollars", "cent", "cents"), "£": ("pound", "pounds", "penny", "pence"),
            "€": ("euro", "euros", "cent", "cents"), "¥": ("yen", "yen", "", "")}
SCALE = {"k": "thousand", "K": "thousand", "m": "million", "M": "million", "mn": "million", "bn": "billion",
         "b": "billion", "B": "billion", "tn": "trillion", "T": "trillion"}
UNITS = {"km/h": "kilometres per hour", "kph": "kilometres per hour", "mph": "miles per hour", "m/s": "metres per second",
         "km": "kilometres", "cm": "centimetres", "mm": "millimetres", "m": "metres", "mi": "miles",
         "kg": "kilograms", "mg": "milligrams", "g": "grams", "lb": "pounds", "lbs": "pounds", "oz": "ounces",
         "ml": "millilitres", "l": "litres", "L": "litres", "ft": "feet", "kWh": "kilowatt hours",
         "kW": "kilowatts", "W": "watts", "V": "volts", "mAh": "milliamp hours", "Hz": "hertz", "kHz": "kilohertz",
         "MHz": "megahertz", "GHz": "gigahertz", "GB": "gigabytes", "MB": "megabytes", "TB": "terabytes",
         "KB": "kilobytes", "kB": "kilobytes", "Mbps": "megabits per second", "ms": "milliseconds",
         "hrs": "hours", "hr": "hours", "h": "hours", "mins": "minutes", "min": "minutes", "sec": "seconds",
         "secs": "seconds", "s": "seconds", "px": "pixels", "dpi": "dots per inch", "fps": "frames per second"}
ABBREV = [(r"\bDr\.(?=\s+[A-Z])", "doctor"), (r"\bMr\.", "mister"), (r"\bMrs\.", "missus"), (r"\bMs\.", "miz"),
          (r"\bProf\.", "professor"), (r"\bSt\.(?=\s+[A-Z])", "saint"), (r"(?<=[a-z] )St\.", "street"),
          (r"\bSt\.", "street"), (r"\bAve\.", "avenue"), (r"\bRd\.", "road"), (r"\bBlvd\.", "boulevard"),
          (r"\bapprox\.", "approximately"), (r"\betc\.", "et cetera"), (r"\be\.g\.", "for example"),
          (r"\bi\.e\.", "that is"), (r"\bvs\.?(?=\s)", "versus"), (r"\bdept\.", "department"),
          (r"\b[Nn]o\.(?=\s*\d)", "number"), (r"\bNos\.(?=\s*\d)", "numbers"), (r"\bext\.", "extension"),
          (r"\bJr\.", "junior"), (r"\bSr\.", "senior"), (r"\bCo\.", "company"), (r"\bLtd\.?", "limited"),
          (r"\bInc\.", "incorporated"), (r"\bmins?\.", "minutes"), (r"\bhrs?\.", "hours"), (r"\bp\.m\.", "p m"),
          (r"\ba\.m\.", "a m"), (r"\b(?<=\d )pm\b", "p m"), (r"\b(?<=\d )am\b", "a m"), (r"\bOK\b", "okay")]
SYMBOLS = [("±", " plus or minus "), ("×", " by "), ("÷", " divided by "), ("≈", " about "), ("≤", " at most "),
           ("≥", " at least "), ("<", " less than "), (">", " greater than "), ("=", " equals "), ("&", " and "),
           ("@", " at "), ("+", " plus "), ("°", " degrees "), ("%", " percent "), ("#", " number "),
           ("~", " about "), ("/", " slash "), ("_", " underscore "), ("*", " star ")]
_FRAC = {(1, 2): "one half", (1, 3): "one third", (2, 3): "two thirds", (1, 4): "one quarter",
         (3, 4): "three quarters", (1, 5): "one fifth", (1, 8): "one eighth", (1, 10): "one tenth"}


def ordinal(n: int) -> str:
    words = spell_number(n).split()
    last = words[-1]
    if last in _ORD_SPECIAL:
        words[-1] = _ORD_SPECIAL[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def digits(s: str) -> str:
    return " ".join(DIGITS[int(c)] for c in s if c.isdigit())


def number(s: str) -> str:
    """'1,234.56' -> words; a leading zero ('007') is read digit by digit."""
    s = s.replace(",", "")
    whole, _, frac = s.partition(".")
    if len(whole) > 1 and whole.startswith("0"):
        out = digits(whole)
    else:
        out = spell_number(int(whole or "0"))
    if frac:
        out += " point " + digits(frac)
    return out


def year(n: int) -> str:
    if 2000 <= n <= 2009:
        return spell_number(n)
    hi, lo = divmod(n, 100)
    if lo == 0:
        return spell_number(hi) + " hundred"
    return spell_number(hi) + " " + (("oh " + spell_number(lo)) if lo < 10 else spell_number(lo))


def spell_letters(s: str) -> str:
    return " ".join(LETTERS[c] if c.isalpha() else DIGITS[int(c)] for c in s.lower() if c.isalnum())


def _date(d: int, m: int, y=None) -> str:
    if not (1 <= m <= 12 and 1 <= d <= 31):
        return None
    out = f"the {ordinal(d)} of {MONTHS[m - 1]}"
    return out + (f" {year(y)}" if y is not None else "")


def _money(m):
    sym, amt, scale = m.group(1), m.group(2), m.group(3)
    one, many, sub1, subs = CURRENCY[sym]
    if scale:
        return f" {number(amt)} {SCALE[scale]} {many} "
    whole, _, frac = amt.replace(",", "").partition(".")
    w = int(whole or "0")
    out = f"{spell_number(w)} {one if w == 1 else many}" if w or not frac else ""
    if frac and int(frac):
        c = int((frac + "0")[:2])
        if sym == "£" and w:
            out += f" {spell_number(c)}"  # "seven pounds fifty"
        elif subs:
            out += (" and " if out else "") + f"{spell_number(c)} {sub1 if c == 1 else subs}"
    return f" {out} "


def _time(m):
    h, mi, ampm = int(m.group(1)), int(m.group(2)), m.group(3)
    if h > 23 or mi > 59:
        return m.group(0)
    hs = spell_number(h)
    if mi == 0:
        out = hs + ("" if ampm else " hundred" if h > 12 or h == 0 else " o'clock")
    elif mi < 10:
        out = f"{hs} oh {spell_number(mi)}"
    else:
        out = f"{hs} {spell_number(mi)}"
    if ampm:
        out += " " + " ".join(ampm.lower().replace(".", "").replace(" ", ""))
    return f" {out} "


def _unit(m):
    n, u = m.group(1), m.group(2)
    word = UNITS[u]
    if n.replace(",", "") in ("1", "1.0"):
        word = {"feet": "foot", "inches": "inch"}.get(word, word[:-1] if word.endswith("s") else word)
    return f" {number(n)} {word} "


def _code(m):
    """An identifier mixing capitals and digits ('AB-4471-Z', 'X7K-29Q', 'B12', '1Z'): letters and digits one by one."""
    return " " + spell_letters(m.group(0)) + " "


def verbalize(text: str) -> str:
    t = " " + text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", " - ").replace("−", "-") + " "
    # e-mails and URLs / file names
    t = re.sub(r"\b[\w.+-]+@[\w-]+(\.[\w-]+)+\b",
               lambda m: " " + m.group(0).replace("@", " at ").replace(".", " dot ").replace("_", " underscore ")
               .replace("-", " dash ") + " ", t)
    t = re.sub(r"\b(?:https?://)?(?:www\.)?[\w-]+(?:\.[a-z]{2,6})+(?:/[\w./-]*)?",
               lambda m: " " + re.sub(r"\bwww\b", "w w w", m.group(0).replace("https://", "").replace("http://", ""))
               .replace(".", " dot ").replace("/", " slash ").replace("_", " underscore ").replace("-", " dash ") + " "
               if re.search(r"\.[a-z]{2,6}\b", m.group(0)) and not re.fullmatch(r"[\d.]+", m.group(0)) else m.group(0), t)
    for pat, rep in ABBREV:
        t = re.sub(pat, rep, t)
    # versions: v2.4.1, "version 3.10", "iOS 17.2", "Python 3.12"
    t = re.sub(r"\b[vV](\d+(?:\.\d+)+)\b", lambda m: " version " + " point ".join(map(spell_number, map(int, m.group(1).split("."))))
               + " ", t)
    t = re.sub(r"(?i)\b(version|release|firmware|ios|android|python|windows|macos|update)\s+(\d+(?:\.\d+)+)\b",
               lambda m: f" {m.group(1)} " + " point ".join(spell_number(int(p)) for p in m.group(2).split(".")) + " ", t)
    t = re.sub(r"(?i)\bios\b", "eye oh ess", t)
    # money (before ranges and minus signs)
    t = re.sub(r"([$£€¥])\s?(\d[\d,]*(?:\.\d+)?)\s?(bn|mn|tn|[kKmMbBT])?\b", _money, t)
    t = re.sub(r"(?<![\w.-])(\d+(?:\.\d+)?)\s?-\s?(\d+(?:\.\d+)?)(?![\d.]|-\d)",
               lambda m: f" {m.group(1)} to {m.group(2)} ", t)
    # temperatures and degrees
    t = re.sub(r"(?<![\w.])([-+]?)(\d+(?:\.\d+)?)\s*°\s?([CF])\b",
               lambda m: f" {'minus ' if m.group(1) == '-' else ''}{number(m.group(2))} degrees "
               f"{'celsius' if m.group(3) == 'C' else 'fahrenheit'} ", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s?°", lambda m: f" {number(m.group(1))} degrees ", t)
    # dates: ISO, D/M/Y, D.M.Y, D/M ; "March 14, 2026" ; "14 March 2026" ; "the 3rd of May"
    t = re.sub(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b",
               lambda m: f" {_date(int(m.group(3)), int(m.group(2)), int(m.group(1))) or m.group(0)} ", t)
    t = re.sub(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4}|\d{2})\b",
               lambda m: f" {_date(int(m.group(1)), int(m.group(2)), int(m.group(3)) + (2000 if len(m.group(3)) == 2 else 0)) or m.group(0)} ", t)
    t = re.sub(r"\b(\d{1,2})/(\d{1,2})\b",
               lambda m: f" {_FRAC.get((int(m.group(1)), int(m.group(2)))) or _date(int(m.group(1)), int(m.group(2))) or (number(m.group(1)) + ' over ' + number(m.group(2)))} ", t)
    mon = r"(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?"
    t = re.sub(mon + r"\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
               lambda m: f" {_MON.get(m.group(1).lower()[:4] if m.group(1).lower().startswith('sept') else m.group(1).lower()[:3], m.group(1).lower())} "
               f"{ordinal(int(m.group(2)))}{' ' + year(int(m.group(3))) if m.group(3) else ''} ", t)
    t = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+" + mon + r"(?:,?\s+(\d{4}))?\b",
               lambda m: f" the {ordinal(int(m.group(1)))} of {_MON.get(m.group(2).lower()[:3], m.group(2).lower())}"
               f"{' ' + year(int(m.group(3))) if m.group(3) else ''} ", t)
    t = re.sub(r"\b(\d{1,2}):([0-5]\d):([0-5]\d)\b", lambda m: " " + " ".join(
        [spell_number(int(m.group(1)))] + [("oh " if int(g) < 10 else "") + spell_number(int(g)) if int(g) else "hundred"
                                           for g in m.group(2, 3)]) + " ", t)
    t = re.sub(r"\b(\d{1,2})\.(\d{2})(?=\s?[ap]\s?m\b)", r"\1:\2", t)
    t = re.sub(r"\b([2-9]\d):([0-5]\d)\b", lambda m: f" {spell_number(int(m.group(1)))} {spell_number(int(m.group(2)))} "
               if int(m.group(1)) > 23 else m.group(0), t)
    # times: 14:30, 07:05, 3 p.m. (abbrev step already made "p m")
    t = re.sub(r"\b(\d{1,2}):(\d{2})(?:\s?([ap]\s?m)\b)?", _time, t)
    t = re.sub(r"\b(\d{1,2})\s?([ap])\s?m\b", lambda m: f" {spell_number(int(m.group(1)))} {m.group(2)} m ", t)
    # ordinals 1st 2nd 3rd 21st
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: f" {ordinal(int(m.group(1)))} ", t)
    # percents and fractions of a whole
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", lambda m: f" {number(m.group(1))} percent ", t)
    # numbers with units
    units = "|".join(sorted(map(re.escape, UNITS), key=len, reverse=True))
    t = re.sub(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(" + units + r")(?![\w/])", _unit, t)
    # scaled numbers without currency: 3.5bn, 10k
    t = re.sub(r"\b(\d+(?:\.\d+)?)(bn|mn|tn|k|K|M)\b", lambda m: f" {number(m.group(1))} {SCALE[m.group(2)]} ", t)
    # phone numbers: +44 20 7946 0018, 07700 900123, 0800 123 4567
    t = re.sub(r"(?<![\w.])(\+\d{1,3}[\s-]?)?(\(?\d{2,5}\)?[\s-]\d{3,4}(?:[\s-]\d{3,4})+|0\d{3,4}[\s-]\d{5,7})(?!\w|\.\d)",
               lambda m: " " + ("plus " + digits(m.group(1)) + " , " if m.group(1) else "")
               + " , ".join(digits(g) for g in re.split(r"[\s-]+", m.group(2).replace("(", "").replace(")", ""))) + " ", t)
    # codes mixing capitals and digits, or capital groups joined by dashes
    t = re.sub(r"\b(?=[A-Z0-9-]*[A-Z])(?=[A-Z0-9-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+)*\b", _code, t)
    t = re.sub(r"\b[A-Z]{1,4}(?:-[A-Z0-9]+)+\b", _code, t)
    # ranges 3-5, 9-5, 12-18 (not dates/codes, handled above)
    t = re.sub(r"(?<![\w.-])(\d+(?:\.\d+)?)\s?-\s?(\d+(?:\.\d+)?)(?![\w.-])", lambda m: f" {number(m.group(1))} to {number(m.group(2))} ", t)
    # dashed digit groups (order 2026-118-4409), long digit runs and IDs with leading zeros: digit by digit
    t = re.sub(r"\b\d+(?:-\d+)+\b", lambda m: " " + " , ".join(digits(g) for g in m.group(0).split("-")) + " ", t)
    t = re.sub(r"(?<![\d,.])(0\d+|\d{5,})(?![\d,]|\.\d)", lambda m: " " + digits(m.group(1)) + " ", t)
    # years
    t = re.sub(r"(?<![\d,.$£€])\b(1[1-9]\d\d|20\d\d)\b(?![\d,]|\.\d)", lambda m: f" {year(int(m.group(1)))} ", t)
    # negative numbers
    t = re.sub(r"(?<![\w])-(\d)", r" minus \1", t)
    # acronyms of 2-5 capitals are spelled ("PDF", "ID", "BA"); a few words are said as words
    t = re.sub(r"\b[A-Z]{2,5}s?\b", lambda m: m.group(0) if m.group(0) in ("NASA", "NATO", "UNESCO", "OK", "BHOLE") else
               " " + spell_letters(m.group(0).rstrip("s")) + ("s" if m.group(0).endswith("s") and len(m.group(0)) > 2 else "") + " ", t)
    for sym, rep in SYMBOLS:
        t = t.replace(sym, rep)
    t = re.sub(r"(?<=[a-zA-Z])\.(?=[a-zA-Z])", " dot ", t)
    return re.sub(r"\s+", " ", t).strip()
