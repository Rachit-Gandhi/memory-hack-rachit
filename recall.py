"""Recall: which stored lines a question gets. No model calls here.

A unit is one fact slot with all its history, so a current value arrives with what it
replaced and what challenges it. Code, not the model, decides each line's status.

Tiers, filled until the token budget:
1. things named in the question or search words
2. things dated on the days the question names
3. keyword hits in facts, and in raw text that produced no fact
4. 'layered' mode only: events in the next two weeks, then the newest facts

TODO: compare 'layered' and 'matches' on the dev questions (score, cited evidence,
tokens used, false answers per mode). Tests come later.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from extract import FREE_TEXT, named_in, tokens
from store import UTC_FORMAT, Store, offset_zone, parse_utc
from writer import USER, normalise

RAW_SHARE = 0.3
SNIPPET = 240
VALUE_CAP = 200
SEARCH_LIMIT = 40
UPCOMING_DAYS = 14
ID_COST = 2
# Lines that are true or still open go in first when room runs out.
LABEL_ORDER = {"current": 0, "unconfirmed": 1, "scheduled": 2}
CANCELLED = {"cancelled", "canceled"}
SEARCHABLE_FIELDS = FREE_TEXT | {"subject", "title"}
WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
STOPWORDS = set("""a about after again am an and any anyone anything are as ask at be been
before being but by can coming could day did do does doing for from get go going had has
have how i if in into is it its keep know last left many me mind my need next of off on or
our out over should so some someone something still than that the their them then there
these thing things this those time to today tomorrow tonight up us usual want was we week
weekend were what when where which who why will with would yesterday you your""".split()
                ) | set(WEEKDAYS)


def visible(hidden: list[dict], message_id: str, part: str, start: int, end: int) -> bool:
    """The one gate for stored text: every line and snippet passes through it.

    Today it hides pending forget requests. The forgetting pass plugs in here.
    """
    return not any(h["message_id"] == message_id and h["part"] == part
                   and start < h["span_end"] and h["span_start"] < end for h in hidden)


def search_words(text: str) -> list[str]:
    words = []
    for word in re.findall(r"\w+", text.casefold()):
        if len(word) < 2 or word in STOPWORDS:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return list(dict.fromkeys(words))


def named_days(question: str, today: date) -> set[date]:
    """The calendar days a question points at with words like 'Thursday'."""
    text = question.casefold()

    def said(pattern):
        return re.search(rf"\b(?:{pattern})\b", text) is not None

    days = set()
    for pattern, offset in (("today|tonight", 0), ("tomorrow", 1), ("yesterday", -1)):
        if said(pattern):
            days.add(today + timedelta(days=offset))
    backwards = said("last|did|was")
    for number, name in enumerate(WEEKDAYS):
        if said(name):
            ahead = (number - today.weekday()) % 7
            days.add(today + timedelta(days=ahead))
            if backwards:
                days.add(today - timedelta(days=(today.weekday() - number) % 7 or 7))
    monday = today - timedelta(days=today.weekday())
    if said("weekend"):
        days.update(monday + timedelta(days=i) for i in (5, 6))
    if said("this week"):
        days.update(monday + timedelta(days=i) for i in range(today.weekday(), 7))
    if said("next week"):
        days.update(monday + timedelta(days=i) for i in range(7, 14))
    return days


def _local(ts: str, offset: str) -> datetime:
    return parse_utc(ts).astimezone(offset_zone(offset))


def _moment(ts: str, precision: str, offset: str) -> str:
    shape = {"minute": "%a %Y-%m-%d %H:%M", "day": "%a %Y-%m-%d", "month": "%Y-%m",
             "year": "%Y"}[precision]
    return _local(ts, offset).strftime(shape)


def _when(row: dict, offset: str, now: str) -> str:
    notes = []
    start, end = row["event_start"], row["event_end"]
    if start:
        text = "on " + _moment(start, row["event_start_precision"], offset)
        if end:
            until = _moment(end, row["event_end_precision"], offset)
            if not text.endswith(until):
                text += f" to {until}"
        notes.append(text + (" (upcoming)" if (end or start) >= now else " (over)"))
    for key, word in (("valid_from", "from"), ("valid_to", "until")):
        if row[key]:
            notes.append(f"{word} " + _moment(row[key], row[f"{key}_precision"], offset))
    return ", ".join(notes) or "-"


def _label(row: dict, versions: dict, now: str) -> str:
    if row["status"] == "conflicting":
        return "unconfirmed"
    if row["status"] == "expired" or (row["valid_to"] and row["valid_to"] < now):
        return "past"
    if row["certainty"] != "stated":
        return row["certainty"]
    starts, ends = versions.get(
        (row["subject"], row["predicate"], row["slot"], row["version"]), (None, None))
    if ends and ends <= now:
        return "past"
    if starts and starts > now:
        return "scheduled"
    return "current"


def _value(obj: dict) -> str:
    value = obj["value"] if set(obj) == {"value"} else obj
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    return " ".join(value.split())[:VALUE_CAP]


def _who(row: dict, names: dict) -> str:
    if row["author_role"] == "user":
        return "you"
    if row["author"]:
        return row["author"]
    if row.get("asserted_by"):
        return names.get(row["asserted_by"], "someone else")
    return "an app record" if row.get("provenance", {}).get("via") == "app" else "someone else"


def _said(row: dict, names: dict) -> str:
    sent = _local(row["ts"], row["utc_offset"])
    return f"said by {_who(row, names)}, {sent:%a %Y-%m-%d %H:%M}"


@dataclass
class Unit:
    """One fact slot: its rows and the lines they render to."""

    subject: str
    rows: list[dict]
    lines: list[dict]
    newest: int  # position of the latest row, so newer units can rank first
    days: set[date]  # local days its event times cover


def _days(rows: list[dict], zone) -> set[date]:
    """The local days the rows' events cover, at most a month each."""
    found = set()
    for row in rows:
        if row["event_start"]:
            first = parse_utc(row["event_start"]).astimezone(zone).date()
            last = parse_utc(row["event_end"] or row["event_start"]).astimezone(zone).date()
            span = min((last - first).days, 31)
            found.update(first + timedelta(days=i) for i in range(span + 1))
    return found


def _lines(rows: list[dict], versions: dict, names: dict, cancelled: set,
           offset: str, stamp: str) -> list[dict]:
    """A slot's lines. Rows asserting the same thing share one that cites every source."""
    groups: dict[tuple, list] = {}
    for row in rows:
        same = row["version"] if row["version"] is not None else normalise(row["object"])
        groups.setdefault((_label(row, versions, stamp), same), []).append(row)
    lines = []
    for (label, _), group in groups.items():
        evidence = [{"message_id": r["message_id"],
                     "text": r["source_text"][r["span_start"]:r["span_end"]]}
                    for r in reversed(group)]
        row = group[-1]
        subject = names.get(row["subject"], "unknown")[:80]
        if row["subject"] in cancelled:
            subject += " (cancelled)"
        quote = " ".join(evidence[0]["text"].split())[:SNIPPET]
        text = " | ".join((
            label, subject, f"{row['predicate']}: {_value(row['object'])}",
            _when(row, offset, stamp), _said(row, names), f'"{quote}"'))
        lines.append({"label": label, "text": text, "evidence": evidence})
    # By status, newest first within one.
    return sorted(reversed(lines), key=lambda line: LABEL_ORDER.get(line["label"], 3))


def _units(store: Store, hidden: list[dict], now: datetime, entities: dict) -> list[Unit]:
    stamp = now.astimezone(UTC).strftime(UTC_FORMAT)
    offset = now.isoformat()[-6:]
    names = {i: "you" if i == USER else e["canonical_name"] for i, e in entities.items()}
    versions = store.versions()
    slots: dict[tuple, list] = {}
    newest = {}
    for order, row in enumerate(store.all_propositions()):
        if visible(hidden, row["message_id"], row["part"], row["span_start"],
                   row["span_end"]):
            key = (row["subject"], row["predicate"], row["slot"])
            slots.setdefault(key, []).append(row)
            newest[key] = order
    cancelled = {
        row["subject"] for rows in slots.values() for row in rows
        if row["predicate"] == "status"
        and str(row["object"].get("value", "")).casefold() in CANCELLED
        and _label(row, versions, stamp) == "current"}
    return [Unit(key[0], rows, _lines(rows, versions, names, cancelled, offset, stamp),
                 newest[key], _days(rows, now.tzinfo))
            for key, rows in slots.items()]


def _raw_lines(hits: list[dict], used: set, hidden: list[dict],
               words: list[str]) -> list[dict]:
    """Message text that produced no fact, in case extraction missed something."""
    lines = []
    for hit in hits:
        key = (hit["message_id"], hit["part"])
        if key in used or hit["author_role"] == "assistant":
            continue
        if hit["type"] == "event" and not SEARCHABLE_FIELDS.intersection(
                hit["part"].split(".")):
            continue
        if not visible(hidden, *key, 0, len(hit["text"])):
            continue
        folded = hit["text"].casefold()
        at = min((i for i in (folded.find(w) for w in words) if i >= 0), default=0)
        start = max(0, min(at - SNIPPET // 3, len(hit["text"]) - SNIPPET))
        snippet = hit["text"][start:start + SNIPPET]
        lines.append({
            "text": " | ".join(("text", _said(hit, {}),
                                f'"{" ".join(snippet.split())}"')),
            "evidence": [{"message_id": hit["message_id"], "text": snippet}]})
    return lines


def _named_units(units: list[Unit], mentions: list[dict], entities: dict,
                 asked: str) -> list[Unit]:
    named = {i for i, e in entities.items() if i != USER and named_in(e, asked)}
    mentioning = {m["proposition_id"] for m in mentions if m["entity_id"] in named}
    return [u for u in units
            if u.subject in named or any(r["id"] in mentioning for r in u.rows)]


def _dated_units(units: list[Unit], entities: dict, days: set[date]) -> list[Unit]:
    # A dated event brings its other details (title, place, status) with it.
    events = {u.subject for u in units
              if u.days & days and entities.get(u.subject, {}).get("kind") == "event"}
    return [u for u in units if u.days & days or u.subject in events]


def _keyword_units(units: list[Unit], entities: dict, words: list[str],
                   hit_parts: set) -> list[Unit]:
    """Units sharing words with the question, or built from a raw hit; best first."""
    def score(unit):
        name = ("" if unit.subject == USER
                else str(entities.get(unit.subject, {}).get("canonical_name", "")))
        text = " ".join([name, *(
            f"{r['predicate'].replace('_', ' ')} {_value(r['object'])}" for r in unit.rows)])
        found = set(re.findall(r"\w+", text.casefold()))
        matched = sum(any(token.startswith(w) for token in found) for w in words)
        in_text = any((r["message_id"], r["part"]) in hit_parts for r in unit.rows)
        return 2 * matched + in_text

    scored = [(score(u), u.newest, u) for u in units]
    return [u for points, _, u in sorted(scored, key=lambda x: x[:2], reverse=True)
            if points]


def _fill_units(units: list[Unit], today: date) -> list[list[Unit]]:
    """Layered mode: what is coming up, then whatever is newest."""
    horizon = {today + timedelta(days=i) for i in range(UPCOMING_DAYS)}
    upcoming = sorted((u for u in units if u.days & horizon),
                      key=lambda u: min(u.days & horizon))
    return [upcoming, sorted(units, key=lambda u: u.newest, reverse=True)]


def _fit(lines, budget: float) -> tuple[list[dict], float]:
    """The lines that fit in order (skipping any too big) and the tokens they use."""
    chosen, used = [], 0
    for line in lines:
        cost = tokens(line["text"]) + ID_COST
        if used + cost <= budget:
            chosen.append(line)
            used += cost
    return chosen, used


def recall(store: Store, question: str, terms: list[str], hidden: list[dict], mode: str,
           budget: int) -> list[dict]:
    """Numbered lines for the question, within `budget` tokens.

    Each is {"id": "L1", "text": ..., "evidence": [{"message_id", "text"}]}.
    """
    now = store.now()
    if now is None:
        return []
    entities = {e["id"]: e for e in store.all_entities()}
    units = _units(store, hidden, now, entities)
    asked = " ".join([question, *terms]).casefold()
    words = search_words(asked)
    hits = []
    if words:
        query = " OR ".join(f'"{w}"*' for w in words)
        hits = store.search_parts(query, SEARCH_LIMIT)

    tiers = [
        _named_units(units, store.all_mentions(), entities, asked),
        _dated_units(units, entities, named_days(question, now.date())),
        _keyword_units(units, entities, words,
                       {(h["message_id"], h["part"]) for h in hits}),
    ]
    if mode == "layered":
        tiers += _fill_units(units, now.date())

    # Raw hits get a reserved share, so many facts cannot crowd them out.
    used_parts = {(r["message_id"], r["part"]) for u in units for r in u.rows}
    raw, raw_cost = _fit(_raw_lines(hits, used_parts, hidden, words), budget * RAW_SHARE)
    ordered = {id(u): u for tier in tiers for u in tier}.values()
    chosen, _ = _fit((line for u in ordered for line in u.lines), budget - raw_cost)
    return [{"id": f"L{n}", "text": f"L{n} | {line['text']}", "evidence": line["evidence"]}
            for n, line in enumerate(chosen + raw, 1)]
