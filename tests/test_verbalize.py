import pytest

from bhole.text import normalize
from bhole.verbalize import ordinal, verbalize, year


def say(t):
    return normalize(verbalize(t))


@pytest.mark.parametrize("text, spoken", [
    ("It is -3.5°C now.", "it is minus three point five degrees celsius now"),
    ("The plan costs $9.99 a month.", "the plan costs nine dollars and ninety nine cents a month"),
    ("Tickets are £7.50 each.", "tickets are seven pounds fifty each"),
    ("We raised €3.5bn.", "we raised three point five billion euros"),
    ("You get 15% off.", "you get fifteen percent off"),
    ("Add 250 ml of milk.", "add two hundred fifty millilitres of milk"),
    ("It weighs 1 kg.", "it weighs one kilogram"),
    ("Due 14/03/2026 at 10:00.", "due the fourteenth of march twenty twenty six at ten o'clock"),
    ("Expires 2027-06-30.", "expires the thirtieth of june twenty twenty seven"),
    ("On March 14, 2026.", "on march fourteenth twenty twenty six"),
    ("Leaves at 07:05.", "leaves at seven oh five"),
    ("Booked for 14:30.", "booked for fourteen thirty"),
    ("After 3 p.m.", "after three p m"),
    ("She was 2nd, he was 21st.", "she was second he was twenty first"),
    ("Call 020 7946 0018.", "call zero two zero seven nine four six zero zero one eight"),
    ("Order 48213907.", "order four eight two one three nine zero seven"),
    ("Code AB-4471-Z.", "code ay bee four four seven one zed"),
    ("Update to v2.4.1.", "update to version two point four point one"),
    ("Takes 3-5 days.", "takes three to five days"),
    ("Only 1/4 left.", "only one quarter left"),
    ("The margin is ±2 mm.", "the margin is plus or minus two millimetres"),
    ("Dr. Patel is on Main St.", "doctor patel is on main street"),
    ("Mail support@example.com.", "mail support at example dot com"),
    ("Open report_v3.pdf.", "open report underscore v three dot pdf"),
    ("Ticket #12.", "ticket number twelve"),
    ("Born in 1990.", "born in nineteen ninety"),
    ("Plain words stay plain.", "plain words stay plain"),
])
def test_spoken_forms(text, spoken):
    assert say(text) == spoken


def test_helpers():
    assert ordinal(1) == "first" and ordinal(22) == "twenty second" and ordinal(40) == "fortieth"
    assert year(2005) == "two thousand five" and year(1905) == "nineteen oh five" and year(1900) == "nineteen hundred"


def test_tts_input_uses_spoken_form():
    from bhole.text import encode
    from bhole.tts import text_to_ids
    assert text_to_ids("15%")[1:-1] == encode("fifteen percent")
