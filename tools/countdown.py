"""Rewrite the release countdown in README.md (between the countdown markers).
Run daily by .github/workflows/countdown.yml.      python tools/countdown.py [YYYY-MM-DD]"""
import datetime as dt
import pathlib
import re
import sys

RELEASE = dt.date(2026, 12, 23)
START, END = "<!-- countdown:start -->", "<!-- countdown:end -->"


def block(today):
    days = (RELEASE - today).days
    if days > 1:
        badge, line = f"{days}%20days%20to%20go", f"**{days} days** until the full release on **23 December 2026**."
    elif days == 1:
        badge, line = "tomorrow", "**Tomorrow.** The full release lands on **23 December 2026**."
    elif days == 0:
        badge, line = "today", "**Release day.** BHOLE drops today, 23 December 2026."
    else:
        badge, line = "out%20now", "**Out now.** Released on 23 December 2026."
    return (f"{START}\n![release](https://img.shields.io/badge/release-{badge}-C8FF2E?style=for-the-badge&labelColor=0B0B0B)\n\n"
            f"{line}\n{END}")


def main():
    today = dt.date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else dt.datetime.now(dt.timezone.utc).date()
    readme = pathlib.Path(__file__).resolve().parent.parent / "README.md"
    text = readme.read_text(encoding="utf-8")
    new = re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: block(today), text, flags=re.S)
    assert START in new, "countdown markers missing from README.md"
    if new != text:
        readme.write_text(new, encoding="utf-8")
    print(block(today).splitlines()[3])


if __name__ == "__main__":
    main()
