"""Structured app records mapped to claims in code: no model call.

An app update to its own record is trusted. Each claim cites the field it came from.
"""
from __future__ import annotations

import traceback
from datetime import datetime

from writer import Writer, normalise, widen

# op -> (record id field, entity kind)
OPS = {
    "add_person": ("id", "person"),
    "add_event": ("id", "event"), "update_event": ("id", "event"),
    "cancel_event": ("id", "event"), "rsvp_event": ("id", "event"),
    "add_task": ("key", "other"), "update_task": ("key", "other"),
    "add_reminder": ("id", "other"), "complete_reminder": ("id", "other"),
    "add_doc": ("id", "other"), "update_doc": ("id", "other"),
}
# op group -> {record field: predicate}
FIELDS = {
    "person": {"email": "email", "phone": "phone", "slack": "slack_handle",
               "team": "team", "title": "title"},
    "event": {"title": "title", "location": "location", "status": "status"},
    "task": {"title": "title", "status": "status", "assignee": "assignee", "due": "due",
             "priority": "priority"},
    "reminder": {"title": "title", "text": "title", "due": "due", "due_at": "due"},
    "doc": {"title": "title", "owner": "owner"},
}


def apply(writer: Writer, data: dict) -> None:
    op = writer.message["op"]
    if op not in OPS:
        return
    id_field, kind = OPS[op]
    record_id = data.get(id_field)
    if not record_id:
        return
    record_id = str(record_id)
    group = op.split("_", 1)[1]
    entity_id = (_person(writer, data, record_id) if group == "person"
                 else _record(writer, data, record_id, kind))
    sender = writer.sender_name()
    asserted_by = writer.resolve(sender)[0] if sender else None
    anchor = f"data.{id_field}"

    def claim(predicate, obj, field, **extra):
        part = field if field in writer.parts else anchor
        if part not in writer.parts:
            return None
        try:
            with writer.store.transaction():
                return writer.write(
                    subject=entity_id, predicate=predicate, obj=obj, part=part,
                    span=(0, len(writer.parts[part]["text"])), trusted=True,
                    asserted_by=asserted_by, provenance={"via": "app", "op": op}, **extra)
        except Exception:
            # One unreadable field must not lose the rest of the record.
            traceback.print_exc()
            return None

    for field, predicate in FIELDS[group].items():
        if field in data:
            times = {}
            if predicate == "due" and data[field]:
                times = _times(writer, data[field], data[field])
            claim(predicate, {"value": data[field]}, f"data.{field}", times=times)

    if group == "event":
        if op == "add_event" and "status" not in data:
            claim("status", {"value": "confirmed"}, anchor)
        if op == "cancel_event":
            claim("status", {"value": "cancelled"}, anchor)
        if op == "rsvp_event" and data.get("response"):
            claim("rsvp", {"value": data["response"]}, "data.response")
        _schedule(writer, entity_id, data, claim)
        if isinstance(data.get("attendees"), list):
            _attendees(writer, entity_id, data["attendees"], claim)
    if op == "complete_reminder":
        claim("completed", {"value": True}, anchor)

    # The record names who may change it.
    for field in ("organizer", "created_by", "owner"):
        name = data.get(field)
        if group in ("event", "doc") and isinstance(name, str) and name != "assistant":
            person = _person_id(writer, name)
            writer.add_trust(entity_id, person, name, f"data.{field}",
                             (0, len(name)), {"via": "app", "op": op})


def _record(writer: Writer, data: dict, record_id: str, kind: str) -> str:
    store = writer.store
    title = data.get("title") if isinstance(data.get("title"), str) else None
    entity = store.get_entity_by_external_id(kind, record_id)
    if entity:
        if title:
            store.update_entity(entity["id"], canonical_name=title)
        return entity["id"]
    # A ticket key is also a name people use for it.
    return store.add_entity(title or record_id, kind, external_id=record_id,
                            aliases=[record_id])


def _person(writer: Writer, data: dict, record_id: str) -> str:
    store = writer.store
    name = str(data.get("name") or record_id)
    handles = [data[k] for k in ("slack", "email") if isinstance(data.get(k), str) and data[k]]
    aliases = [name.split()[0]] if len(name.split()) > 1 else []
    entity = store.get_entity_by_external_id("person", record_id)
    entity_id = entity["id"] if entity else None
    if entity_id is None:
        matches = {m for handle in handles for m in writer.lookup(handle)}
        if len(matches) == 1:
            found = store.get_entity(matches.pop())
            if found["external_id"] is None:
                entity_id = found["id"]
    if entity_id is None:
        return store.add_entity(name, "person", aliases=aliases, handles=handles,
                                external_id=record_id)
    store.update_entity(entity_id, canonical_name=name, aliases=aliases, handles=handles,
                        external_id=record_id)
    return entity_id


def _person_id(writer: Writer, name: str) -> str:
    entity = writer.store.get_entity_by_external_id("person", name)
    return entity["id"] if entity else writer.resolve(name)[0]


def _times(writer: Writer, start, end) -> dict:
    times = {}
    for key, value, is_end in (("event_start", start, False), ("event_end", end, True)):
        if value:
            try:
                times[key], times[f"{key}_precision"] = widen(
                    value, writer.message["utc_offset"], end=is_end)
            except (ValueError, OverflowError):
                pass
    return times


def _schedule(writer: Writer, entity_id: str, data: dict, claim) -> None:
    if not (data.get("start") or data.get("end")):
        return
    rows = [r for r in writer.store.slot_rows(entity_id, "schedule", "")
            if r["version"] is not None]
    old = max(rows, key=lambda r: r["version"])["object"] if rows else {}
    start = data.get("start") or old.get("start")
    end = data.get("end")
    if not end and old.get("end"):
        end = old["end"]
        if data.get("start") and old.get("start"):
            # Moved without a new end: keep the length.
            try:
                length = (datetime.fromisoformat(old["end"])
                          - datetime.fromisoformat(old["start"]))
                end = (datetime.fromisoformat(data["start"]) + length).isoformat()
            except (ValueError, TypeError):
                end = None
    obj = {key: value for key, value in (("start", start), ("end", end)) if value}
    claim("schedule", obj, "data.start" if data.get("start") else "data.end",
          times=_times(writer, start, end))


def _attendees(writer: Writer, entity_id: str, attendees: list, claim) -> None:
    listed = set()
    for index, person in enumerate(attendees):
        if not isinstance(person, str) or not person:
            continue
        slot = normalise(person)
        listed.add(slot)
        claim("attendee", {"value": person}, f"data.attendees.{index}", slot=slot)
    # Anyone dropped from the full list is a new version, not a retraction.
    for row in writer.store.current_claims(entity_id):
        if (row["predicate"] == "attendee" and row["slot"] not in listed
                and row["object"].get("attending", True)):
            claim("attendee", {"value": row["object"]["value"], "attending": False},
                  "data.id", slot=row["slot"])
