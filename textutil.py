"""Small text helpers shared by recall and forgetting."""
from __future__ import annotations

import re

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
STOPWORDS = set("""a about after again am an and any anyone anything are as ask at be been
before being but by can coming could day did do does doing for from get go going had has
have how i if in into is it its keep know last left many me mind my need next of off on or
our out over should so some someone something still than that the their them then there
these thing things this those time to today tomorrow tonight up us usual want was we week
weekend were what when where which who why will with would yesterday you your""".split()
                ) | set(WEEKDAYS)
# Sentence ends, new lines, and 'and my ...' style joins. 'Dr. Shah' stays whole.
CLAUSE_BREAK = re.compile(
    r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<!\bSt)[.!?;]+(?=\s|$)|\n"
    r"|,?\s+(?:and|but)\s+(?=(?:my|i|i'm|i've|we|our)\b)", re.IGNORECASE)


def search_words(text: str) -> list[str]:
    """The words worth searching for, singular where that is easy."""
    words = []
    for word in re.findall(r"\w+", text.casefold()):
        if (len(word) < 2 and not word.isdigit()) or word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return list(dict.fromkeys(words))


def has_word(text: str, words) -> bool:
    """True if any search word starts a word of `text`; numbers must match exactly."""
    found = set(re.findall(r"\w+", text.casefold()))
    return any(w in found if w.isdigit() else any(t.startswith(w) for t in found)
               for w in words)


def clauses(text: str) -> list[tuple[int, int]]:
    """Character spans of the smallest pieces that can be removed on their own."""
    spans, start = [], 0
    for match in CLAUSE_BREAK.finditer(text):
        spans.append((start, match.end() if match.group()[0] in ".!?;" else match.start()))
        start = match.end()
    spans.append((start, len(text)))
    trimmed = []
    for begin, end in spans:
        piece = text[begin:end]
        begin += len(piece) - len(piece.lstrip())
        end -= len(piece) - len(piece.rstrip())
        if begin < end:
            trimmed.append((begin, end))
    return trimmed
