"""Does what the answer claims appear in the lines it cites? Checked in code.

Numbers, times, months, weekdays and names are compared. A claim marked computed may state
a new number if the inputs it names are in its cited lines or are today's date, with at
least one from the lines. Words alone ("coffee" for
"tea") are not checked.
"""
from __future__ import annotations

import re
from datetime import date

MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december")
DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
MONTH_WORDS = {**{m: i for i, m in enumerate(MONTHS, 1)},
               **{m[:3]: i for i, m in enumerate(MONTHS, 1)}, "sept": 9}
DAY_WORDS = {**{d: i for i, d in enumerate(DAYS)}, **{d[:3]: i for i, d in enumerate(DAYS)},
             "tues": 1, "thur": 3, "thurs": 3}
# Capitalised words that are not names.
PLAIN = set("""a add also am an and any are as at be before but by can confirmed current
currently did do don dr due for from has have he her here his i if in is it its keep last
make may maybe mr mrs ms my next no not note now of ok on only or our past pm remember
she so still tentative that the their then there these they this those to today tomorrow
tonight unconfirmed until was we were what when where which who will with yes yesterday
yet you your""".split())
ISO = re.compile(r"\b(\d{4})-(\d\d)-(\d\d)")
HALF_DAY = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*([ap])\.?\s?m\b\.?", re.IGNORECASE)
CLOCK = re.compile(r"\b(\d{1,2}):(\d\d)\b")
NUMBER = re.compile(r"\d+")
# Line ids and list numbering are not claims.
NOISE = re.compile(r"\(?\bL\d+\b\)?|^\s*\d+[.)]\s", re.MULTILINE)
MONTH_DAY = re.compile(r"\b([A-Z][a-z]{2,8})\.? (\d{1,2})\b")
WORD = re.compile(r"@[\w.]*\w|[^\W\d_][\w'’]*")


def values(text: str, source: bool = False, year: int | None = None) -> set[tuple]:
    """The checkable values in a text. A source also supports the other ways to say them."""
    found: set[tuple] = set()

    def date_values(match):
        try:
            day = date(int(match[1]), int(match[2]), int(match[3]))
        except ValueError:
            return match[0]
        found.update({("number", day.year), ("number", day.day), ("month", day.month)})
        if source:
            found.update({("weekday", day.weekday()), ("number", day.month)})
        return " "

    def half_day(match):
        hour = int(match[1]) % 12 + (12 if match[3].casefold() == "p" else 0)
        found.add(("time", hour, int(match[2] or 0)))
        return " "

    def clock(match):
        hour, minute = int(match[1]), int(match[2])
        found.add(("time", hour, minute))
        # A bare '7:30' in a source may mean either half of the day.
        if source and hour < 12 and len(match[1]) == 1:
            found.add(("time", hour + 12, minute))
        return " "

    if source and year:
        for name, day in MONTH_DAY.findall(text):
            if name.casefold() in MONTH_WORDS:
                try:
                    when = date(year, MONTH_WORDS[name.casefold()], int(day))
                except ValueError:
                    continue
                found.add(("weekday", when.weekday()))
    text = ISO.sub(date_values, text)
    text = HALF_DAY.sub(half_day, text)
    text = CLOCK.sub(clock, text)
    found.update(("number", int(n)) for n in NUMBER.findall(text))
    for word in re.findall(r"[A-Za-z]+", text):
        folded = word.casefold()
        # 'may', 'sat' and 'sun' are ordinary words unless capitalised.
        if not source and folded in ("may", "sat", "sun", "march") and word.islower():
            continue
        if folded in MONTH_WORDS and not (not source and word == "May"
                                          and not re.search(r"\d\s+May\b|\bMay\s+\d", text)):
            found.add(("month", MONTH_WORDS[folded]))
        if folded in DAY_WORDS:
            found.add(("weekday", DAY_WORDS[folded]))
    return found


def _stem(word: str) -> str:
    return re.sub(r"['’]s?$", "", word.casefold())


def names(text: str, known: set[str]) -> set[str]:
    """Handles, known names, and other capitalised words inside a sentence."""
    found = set()
    text = re.sub(r"\b(Dr|Mr|Mrs|Ms|St)\.", r"\1", text)
    for sentence in re.split(r"(?<=[.!?:])\s+|\n", text):
        for index, word in enumerate(WORD.findall(sentence)):
            stem = _stem(word)
            if stem in PLAIN or stem in MONTH_WORDS or stem in DAY_WORDS:
                continue
            if word.startswith("@") or (word[0].isupper() and (index or stem in known)):
                found.add(stem.lstrip("@"))
    return found


def _inputs_hold(inputs: list[str], source: str, today: str) -> bool:
    """Every input is stored or is today's date; at least one is stored and not today."""
    return (all(i and (i in source or i in today) for i in inputs)
            and any(i in source and i not in today for i in inputs))


def supported(answer: str, claims, lines: list[dict], asked: str,
              entity_names: list[str]) -> tuple[list[dict], str] | str:
    """(cited lines, text to give) if every claim holds up, otherwise why not.

    The text is the answer itself, or the claims joined together when the answer says
    something that no claim supports.
    """
    if not isinstance(claims, list) or not claims:
        return "The answer made no cited claim"
    known = {_stem(w) for name in entity_names for w in WORD.findall(name)} - PLAIN
    year = re.search(r"\b(\d{4})-\d\d-\d\d", asked)
    year = int(year[1]) if year else None
    by_id = {line["id"]: line for line in lines}

    today = asked.split("\n", 1)[0]

    def check(text, source):
        # The question may supply names, but never the values that answer it.
        text = NOISE.sub(" ", text)
        have = values(f"{source} {today}", source=True, year=year)
        words = {_stem(w).lstrip("@") for w in WORD.findall(f"{source} {asked}")}
        words |= {piece for w in words for piece in w.split(".")}
        return values(text) - have, names(text, known) - words

    used, worked_out = [], set()
    for claim in claims:
        if not isinstance(claim, dict) or not isinstance(claim.get("text"), str):
            return "A claim could not be read"
        cite = claim.get("cite")
        cited = [by_id[i] for i in cite if isinstance(i, str) and i in by_id] \
            if isinstance(cite, list) else []
        if not cited:
            return "A claim cited no supplied line"
        source = " ".join(line["text"].split(" | ", 1)[1] for line in cited)
        bad_values, bad_names = check(claim["text"], source)
        inputs = claim.get("inputs")
        if claim.get("computed") is True and isinstance(inputs, list) and _inputs_hold(
                [str(i).strip().casefold() for i in inputs], source.casefold(),
                today.casefold()):
            worked_out |= {v for v in bad_values if v[0] == "number"}
            bad_values = {v for v in bad_values if v[0] != "number"}
        if bad_values or bad_names:
            return "A claim states something its cited lines do not"
        used += [line for line in cited if line not in used]

    source = " ".join(line["text"].split(" | ", 1)[1] for line in used)
    bad_values, bad_names = check(answer, source)
    if bad_values - worked_out or bad_names:
        answer = " ".join(_sentence(claim["text"]) for claim in claims)
    return used, answer


def _sentence(text: str) -> str:
    text = text.strip()
    return text if text.endswith((".", "!", "?")) else f"{text}."
