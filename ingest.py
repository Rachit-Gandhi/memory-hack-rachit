"""One message in: raw text first, then app records in code, then free text via the model."""
from __future__ import annotations

import traceback

import app_events
import extract
import forget
from store import Store
from writer import USER, Rejected, Writer, is_protected


def ingest(store: Store, llm, message: dict) -> list[dict]:
    """Update memory for one message, then carry out any forget request in it.

    Returns those requests. A repeated id changes nothing. A failure after the raw text
    is stored is logged, never raised, so the message itself is kept.
    """
    if not store.add_message(message):
        return []
    record = store.get_message(message["id"])
    writer = Writer(store, record)
    if record["type"] == "event":
        data = message.get("data") or {}
        try:
            with store.transaction():
                _learn_user_handles(writer, data)
                app_events.apply(writer, data)
        except Exception:
            traceback.print_exc()
    if not extract.needs_model(record):
        return []
    result = None
    try:
        # The model is called outside any transaction.
        result = extract.extract(store, llm, record)
        with store.transaction():
            _write(writer, result)
    except Exception:
        traceback.print_exc()
    requests = [{"message_id": record["id"], "part": f["part"],
                 "span_start": f["span"][0], "span_end": f["span"][1]}
                for f in (result.forgets if result else [])]
    if result is None or result.unread:
        # A request in the unread text must not be missed.
        requests += [r for r in forget.detect(record) if not any(
            r["part"] == q["part"] and r["span_start"] < q["span_end"]
            and q["span_start"] < r["span_end"] for q in requests)]
    if requests:
        try:
            forget.run(store, llm, record, requests,
                       result.calls if result else 2, result.spent if result else 0)
        except Exception:
            traceback.print_exc()
    return requests


def _learn_user_handles(writer: Writer, data: dict) -> None:
    """The user's own handles, from what they send or what is sent only to them."""
    op, source, to = writer.message["op"], writer.message["source"], data.get("to")
    handle = None
    if source == "user" and op in ("add_message", "add_email"):
        handle = data.get("from")
    elif source == "inbound" and op == "add_message" and not data.get("channel"):
        handle = to
    elif source == "inbound" and op == "add_email" and data.get("folder", "inbox") == "inbox":
        handle = to
    if isinstance(handle, list):
        handle = handle[0] if len(handle) == 1 else None
    if isinstance(handle, str) and handle:
        writer.ensure_user()
        writer.store.update_entity(USER, handles=[handle])


def _overlaps(item: dict, forgets: list[dict]) -> bool:
    return any(item["part"] == f["part"] and item["span"][0] < f["span"][1]
               and f["span"][0] < item["span"][1] for f in forgets)


def _write(writer: Writer, result) -> None:
    store = writer.store
    sender = writer.sender_name()
    # Trust first, so it applies to facts in the same message.
    for item in result.trust:
        if _overlaps(item, result.forgets):
            continue
        try:
            with store.transaction():
                person, doubtful = writer.resolve(item["person"], result.entity_refs)
                about, unsure = writer.resolve(item["about"], result.entity_refs)
                if not (doubtful or unsure):
                    writer.add_trust(about, person, item["person"], item["part"],
                                     item["span"], {"via": "model"})
        except Exception:
            traceback.print_exc()
    for item in result.facts:
        if _overlaps(item, result.forgets):
            continue
        try:
            with store.transaction():
                _write_fact(writer, result, item, sender)
        except Rejected as error:
            print(f"Rejected fact: {error}", flush=True)
        except Exception:
            traceback.print_exc()


def _write_fact(writer: Writer, result, item: dict, sender: str | None) -> None:
    store = writer.store
    role, predicate = item["role"], item["predicate"]
    subject, doubtful = writer.resolve(item["subject"], result.entity_refs)
    if role != "user" and is_protected(predicate, subject):
        raise Rejected(f"{predicate} needs the user's own words")
    candidates = {item["subject"]: doubtful} if doubtful else {}
    # Who said it comes from the message itself, never from the model.
    asserted_by = None
    if role == "user":
        asserted_by = writer.ensure_user()
    elif sender:
        asserted_by = writer.resolve(sender)[0]
    # A colleague's own words saying a value changed are enough; pasted text never is.
    colleague = item["change"] and not item["quoted"] and writer.from_colleague()
    trusted = role == "user" or bool(
        asserted_by and (colleague or writer.may_change(subject, asserted_by)))
    slot = None
    target = store.get_proposition(result.fact_refs.get(item["replaces"], ""))
    if target and (target["subject"], target["predicate"]) == (subject, predicate):
        slot = target["slot"]
    provenance = {"via": "model"}
    if candidates:
        provenance["candidates"] = candidates
    proposition_id = writer.write(
        subject=subject, predicate=predicate, obj=item["object"], part=item["part"],
        span=item["span"], certainty=item["certainty"], trusted=trusted, slot=slot,
        times=item["times"], asserted_by=asserted_by, provenance=provenance)
    text = writer.parts[item["part"]]["text"]
    for name in item["mentions"]:
        start = text.casefold().find(name.casefold()) if name else -1
        if start >= 0:
            entity_id, _ = writer.resolve(name, result.entity_refs)
            store.add_mention(proposition_id, entity_id, text[start:start + len(name)],
                              [start, start + len(name)])
