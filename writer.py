"""Turns a validated claim into rows: names, dates, versions, conflicts and trust."""
from __future__ import annotations

import calendar
import json
import re
from datetime import UTC, datetime

from store import UTC_FORMAT, Store, canonical_json, offset_zone

USER = "user"
SELF_NAMES = {"user", "me", "i", "myself", "the user"}
MULTI_VALUED = {"allergy", "preference", "dislike", "standing_instruction", "attendee",
                "trusted_source",
                # Categories and catch-alls: each value is its own item.
                "activity", "plan", "task", "travel", "relationship", "notice", "event",
                "other"}
# About the user these hold many unrelated things at once; about a named thing, one.
USER_ITEMS = {"deadline", "status", "schedule", "owner"}
TIME_FIELDS = ("valid_from", "valid_to", "event_start", "event_end")
_DATE = re.compile(r"(\d{4})(?:-(\d\d)(?:-(\d\d)(?:[T ](\d\d):(\d\d)(?::(\d\d)(?:\.\d+)?)?"
                   r"(Z|[+-]\d\d:?\d\d)?)?)?)?")


# Sharing one of these domains does not make two people colleagues.
PUBLIC_MAIL = {"gmail.com", "googlemail.com", "outlook.com", "hotmail.com", "live.com",
               "yahoo.com", "icloud.com", "proton.me", "protonmail.com"}


class Rejected(ValueError):
    """The claim breaks a rule and must not be stored."""


def widen(value: str, offset: str, end: bool = False) -> tuple[str, str]:
    """A local or partial date -> (UTC text, precision). `end` takes the period's end."""
    match = _DATE.fullmatch(str(value).strip())
    if not match:
        raise Rejected(f"unreadable date: {value!r}")
    year, month, day, hour, minute, second, zone = match.groups()
    precision = ("minute" if hour else "day" if day else "month" if month else "year")
    y = int(year)
    m = int(month) if month else (12 if end else 1)
    d = int(day) if day else (calendar.monthrange(y, m)[1] if end else 1)
    if hour:
        clock = (int(hour), int(minute), int(second or 0))
    else:
        clock = (23, 59, 59) if end else (0, 0, 0)
    tz = offset_zone(offset)
    if zone:
        tz = UTC if zone == "Z" else offset_zone(f"{zone[:3]}:{zone[-2:]}")
    moment = datetime(y, m, d, *clock, tzinfo=tz)
    return moment.astimezone(UTC).strftime(UTC_FORMAT), precision


def normalise(value) -> str:
    """Comparison form of a value: case and spacing do not make it different."""
    def fold(item):
        if isinstance(item, dict):
            return {key: fold(child) for key, child in item.items()}
        if isinstance(item, list):
            return [fold(child) for child in item]
        if isinstance(item, str):
            return " ".join(item.split()).casefold()
        return item
    return canonical_json(fold(value))


def is_protected(predicate: str, subject: str) -> bool:
    """Claims only the user's own words may create."""
    if predicate in ("standing_instruction", "trusted_source"):
        return True
    return subject == USER and (predicate in ("preference", "dislike")
                                or predicate.startswith("routine_"))


def _first_stater(rows: list[dict], version: int) -> str | None:
    """Who set this version: its oldest row that was not an unconfirmed challenge."""
    return next((r["asserted_by"] for r in rows if r["version"] == version
                 and "challenge" not in json.loads(r["provenance"])), None)


class Writer:
    def __init__(self, store: Store, message: dict) -> None:
        self.store = store
        self.message = message
        self.parts = {part["part"]: part for part in message["parts"]}

    # Names

    def ensure_user(self) -> str:
        if not self.store.get_entity(USER):
            self.store.add_entity("User", "person", id=USER)
        return USER

    def lookup(self, name: str) -> list[str]:
        if name.casefold() in SELF_NAMES:
            return [self.ensure_user()]
        ids = [entity["id"] for entity in self.store.find_entities(name)
               if entity["merged_into"] is None]
        # A handle learned as the user's own wins over a record that also has it.
        return [USER] if USER in ids else ids

    def resolve(self, name: str, refs: dict | None = None) -> tuple[str, list[str]]:
        """(entity id, candidate ids). Candidates are non-empty only when ambiguous."""
        name = " ".join(str(name).split())
        if not name:
            raise Rejected("empty name")
        if refs and name in refs:
            return refs[name], []
        if re.fullmatch(r"[EF]\d+", name):
            raise Rejected(f"unknown candidate id {name}")
        matches = self.lookup(name)
        if len(matches) == 1:
            return matches[0], []
        handle = [name] if "@" in name else []
        if not matches:
            kind = "person" if handle else "other"
            return self.store.add_entity(name, kind, handles=handle), []
        # Never guess between several: use a bare entity carrying just this name.
        bare = []
        for entity_id in matches:
            entity = self.store.get_entity(entity_id)
            if (entity["external_id"] is None
                    and entity["canonical_name"].casefold() == name.casefold()):
                bare.append(entity_id)
        if len(bare) == 1:
            return bare[0], [m for m in matches if m != bare[0]]
        return self.store.add_entity(name, "person", handles=handle), matches

    def may_change(self, entity_id: str, person_id: str) -> bool:
        """Has the user, or the record, given this sender the right to change it?

        Rights given to 'Nikhil' also cover '@nikhil' when that name has no other handle.
        A longer handle such as '@nikhil.k' does not match.
        """
        if self.store.is_trusted(entity_id, person_id):
            return True
        person = self.store.get_entity(person_id)
        name = person["canonical_name"] if person else ""
        if not name.startswith("@"):
            return False
        named = [self.store.get_entity(i) for i in self.lookup(name[1:])]
        return (len(named) == 1 and not named[0]["handles"]
                and self.store.is_trusted(entity_id, named[0]["id"]))

    def from_colleague(self) -> bool:
        """Is this a work-chat message from an @handle, or mail from the user's domain?"""
        sender, op = self.sender_name(), self.message["op"]
        if self.message["source"] != "inbound" or not sender:
            return False
        if op == "add_message":
            return sender.startswith("@")
        folder = self.parts.get("data.folder", {}).get("text", "inbox")
        if op != "add_email" or folder != "inbox" or sender.startswith("@"):
            return False
        user = self.store.get_entity(USER)
        own = {h.rpartition("@")[2].casefold() for h in (user["handles"] if user else [])
               if h.find("@") > 0}
        domain = sender.rpartition("@")[2].strip(" >").casefold()
        return "@" in sender and domain in own - PUBLIC_MAIL

    def sender_name(self) -> str | None:
        for part in ("data.from", "data.author", "data.by"):
            if part in self.parts:
                return self.parts[part]["text"]
        return None

    # Claims

    def write(self, *, subject: str, predicate: str, obj: dict, part: str,
              span: tuple[int, int], certainty: str = "stated", trusted: bool = False,
              slot: str | None = None, times: dict | None = None,
              asserted_by: str | None = None, provenance: dict | None = None) -> str:
        """Store one claim, deciding its version or conflict."""
        times = dict(times or {})
        received = self.message["ts"]
        # A fact that already ended must not replace the current one.
        if certainty == "stated" and times.get("valid_to") and times["valid_to"] < received:
            certainty = "tentative"
        if slot is None:
            slot = ""
            if predicate in MULTI_VALUED or (subject == USER and predicate in USER_ITEMS):
                slot = normalise(obj.get("value", obj))
            elif predicate == "routine_exception":
                slot = (times.get("event_start") or "")[:10]
        rows = self.store.slot_rows(subject, predicate, slot)
        versioned = [r for r in rows if r["version"] is not None and r["status"] != "retracted"]
        current = max(versioned, key=lambda r: r["version"], default=None)
        status, version, challenged, replacing = "active", None, None, False
        # Whoever first stated the current value may change it; repeating it earns nothing.
        if current and asserted_by:
            trusted = trusted or asserted_by == _first_stater(versioned, current["version"])
        if certainty == "stated":
            next_version = max((r["version"] or 0 for r in rows), default=0) + 1
            if current is None:
                version = next_version
            elif normalise(current["object"]) == normalise(obj):
                version, obj = current["version"], current["object"]
            elif trusted:
                version, replacing = next_version, True
            else:
                status, challenged = "conflicting", current["id"]
                # Kept if confirmed later: the confirmer, not this source, set the value.
                provenance = {**(provenance or {}), "challenge": True}
        object_type = ("schedule" if predicate == "schedule" else
                       "routine" if predicate.startswith("routine_") else "text")
        proposition_id = self.store.add_proposition(
            subject=subject, predicate=predicate, slot=slot, version=version,
            object_type=object_type, object=obj, message_id=self.message["id"], part=part,
            span_start=span[0], span_end=span[1], certainty=certainty, status=status,
            conflicts_with=challenged, asserted_by=asserted_by, provenance=provenance,
            **times)
        if replacing:
            self._settle_challenges(rows, proposition_id, version, obj)
        return proposition_id

    def _settle_challenges(self, rows, new_id, version, obj) -> None:
        for row in rows:
            if row["status"] != "conflicting":
                continue
            if normalise(row["object"]) == normalise(obj):
                # The challenge turned out right: it now supports the new value.
                self.store.update_proposition(row["id"], status="active", version=version,
                                              conflicts_with=None, object=obj)
            else:
                self.store.update_proposition(row["id"], status="conflicting", version=None,
                                              conflicts_with=new_id, object=row["object"])

    def add_trust(self, entity_id: str, person_id: str, person: str, part: str,
                  span: tuple[int, int], provenance: dict) -> None:
        proposition_id = self.write(
            subject=entity_id, predicate="trusted_source", obj={"value": person},
            slot=person_id, part=part, span=span, trusted=True, asserted_by=None,
            provenance=provenance)
        self.store.add_trusted_user(entity_id, person_id, proposition_id)
