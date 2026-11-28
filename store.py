"""SQLite storage for the memory service. The schema lives in schema.sql.

This layer only stores and reads. What replaces, conflicts with or is forgotten is
decided by the callers.
"""
from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

SCHEMA = Path(__file__).with_name("schema.sql")
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
PROPOSITION_COLUMNS = (
    "id", "subject", "predicate", "slot", "version", "object_type", "object",
    "valid_from", "valid_from_precision", "valid_to", "valid_to_precision",
    "event_start", "event_start_precision", "event_end", "event_end_precision",
    "status", "conflicts_with", "certainty", "message_id", "part", "span_start",
    "span_end", "provenance", "asserted_by", "observed_at",
)


def canonical_json(value) -> str:
    """One spelling per value: the schema's version triggers compare this text."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def parse_timestamp(ts: str) -> tuple[str, str]:
    """'2026-11-03T19:50:00+05:30' -> ('2026-11-03T14:20:00Z', '+05:30').

    A timestamp without an offset is read as UTC.
    """
    moment = datetime.fromisoformat(ts)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    minutes = int(moment.utcoffset().total_seconds()) // 60
    sign = "-" if minutes < 0 else "+"
    offset = f"{sign}{abs(minutes) // 60:02d}:{abs(minutes) % 60:02d}"
    return moment.astimezone(UTC).strftime(UTC_FORMAT), offset


def offset_zone(offset: str) -> timezone:
    """'+05:30' -> the matching fixed timezone."""
    delta = timedelta(hours=int(offset[1:3]), minutes=int(offset[4:6]))
    return timezone(-delta if offset[0] == "-" else delta)


def parse_utc(ts: str) -> datetime:
    """A stored timestamp as an aware datetime."""
    return datetime.strptime(ts, UTC_FORMAT).replace(tzinfo=UTC)


def _leaves(value, path: str):
    """(path, text) for every non-empty scalar under value."""
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _leaves(child, f"{path}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _leaves(child, f"{path}.{index}")
    elif isinstance(value, str):
        if value:
            yield path, value
    elif value is not None:
        yield path, json.dumps(value)


def message_parts(message: dict) -> list[tuple[str, str, str | None, str]]:
    """(part, author_role, author, text) rows for a chat or an app event."""
    if message["type"] == "chat":
        rows = []
        for index, turn in enumerate(message.get("turns") or []):
            role = turn.get("role")
            if role not in ("user", "assistant"):
                role = "other"
            if turn.get("content"):
                rows.append((f"turns.{index}", role, None, str(turn["content"])))
        return rows
    data = message.get("data") or {}
    # Anything not clearly from the user or the assistant is least trusted.
    source = message.get("source")
    role = source if source in ("user", "assistant") else "other"
    author = data.get("from") or data.get("author")
    if not isinstance(author, str):
        author = None
    return [(part, role, author, text) for part, text in _leaves(data, "data")]


class Store:
    def __init__(self, path: str) -> None:
        self.path = str(path)
        # The server is threaded and a timed-out request may still be running.
        self._lock = threading.RLock()
        self._depth = 0
        self.conn: sqlite3.Connection | None = None
        self._open()

    def _open(self) -> None:
        # Default rollback journal, not WAL, so old text does not linger in a log.
        self.conn = sqlite3.connect(self.path, check_same_thread=False,
                                    isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        # Also sets foreign_keys and secure_delete for this connection.
        self.conn.executescript(SCHEMA.read_text(encoding="utf-8"))

    def close(self) -> None:
        with self._lock:
            if self.conn is not None:
                self.conn.close()
                self.conn = None

    def reset(self) -> None:
        """Delete the database files and start again from the schema."""
        with self._lock:
            if self._depth:
                raise RuntimeError("cannot reset inside a transaction")
            self.close()
            for suffix in ("", "-journal", "-wal", "-shm"):
                Path(self.path + suffix).unlink(missing_ok=True)
            self._open()

    @contextmanager
    def transaction(self):
        """All or nothing. Nests, so helpers can be grouped by a caller."""
        with self._lock:
            name = f"sp{self._depth}"
            self.conn.execute(f"SAVEPOINT {name}")
            self._depth += 1
            try:
                yield self.conn
                self.conn.execute(f"RELEASE {name}")
            except BaseException:
                # Some errors make SQLite roll everything back by itself.
                if self.conn.in_transaction:
                    self.conn.execute(f"ROLLBACK TO {name}")
                    self.conn.execute(f"RELEASE {name}")
                raise
            finally:
                self._depth -= 1

    def _one(self, sql: str, params=()) -> dict | None:
        with self._lock:
            row = self.conn.execute(sql, params).fetchone()
        return dict(row) if row else None

    def _all(self, sql: str, params=()) -> list[dict]:
        with self._lock:
            return [dict(row) for row in self.conn.execute(sql, params)]

    # Messages

    def add_message(self, message: dict) -> bool:
        """Store a message and its text. False if the id is already stored."""
        ts, offset = parse_timestamp(message["ts"])
        kind = message.get("type")
        if kind not in ("chat", "event"):
            raise ValueError(f"unknown message type: {kind!r}")
        source = message.get("source")
        if source not in ("inbound", "user", "assistant"):
            source = None
        rows = message_parts(message)
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM messages WHERE id = ?", (message["id"],)).fetchone():
                return False
            db.execute(
                "INSERT INTO messages (id, ts, utc_offset, type, source, op) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (message["id"], ts, offset, kind, source, message.get("op")))
            db.executemany(
                "INSERT INTO message_parts (message_id, part, author_role, author, text) "
                "VALUES (?, ?, ?, ?, ?)",
                [(message["id"], *row) for row in rows])
        return True

    def get_message(self, message_id: str) -> dict | None:
        with self._lock:
            message = self._one("SELECT * FROM messages WHERE id = ?", (message_id,))
            if message:
                message["parts"] = self._all(
                    "SELECT part, author_role, author, text FROM message_parts "
                    "WHERE message_id = ? ORDER BY id", (message_id,))
        return message

    def now(self) -> datetime | None:
        """Time of the last message received, in that message's own offset."""
        row = self._one("SELECT ts, utc_offset FROM messages ORDER BY rowid DESC LIMIT 1")
        if row is None:
            return None
        return parse_utc(row["ts"]).astimezone(offset_zone(row["utc_offset"]))

    # Entities

    def add_entity(self, canonical_name: str, kind: str, *, id: str | None = None,
                   aliases=(), handles=(), external_id: str | None = None) -> str:
        entity_id = id or uuid.uuid4().hex
        with self.transaction() as db:
            db.execute(
                "INSERT INTO entities (id, canonical_name, kind, aliases, handles, "
                "external_id) VALUES (?, ?, ?, ?, ?, ?)",
                (entity_id, canonical_name, kind, canonical_json(list(aliases)),
                 canonical_json(list(handles)), external_id))
        return entity_id

    @staticmethod
    def _entity(row: dict | None) -> dict | None:
        if row:
            row["aliases"] = json.loads(row["aliases"])
            row["handles"] = json.loads(row["handles"])
        return row

    def get_entity(self, entity_id: str) -> dict | None:
        return self._entity(self._one("SELECT * FROM entities WHERE id = ?", (entity_id,)))

    def get_entity_by_external_id(self, kind: str, external_id: str) -> dict | None:
        return self._entity(self._one(
            "SELECT * FROM entities WHERE kind = ? AND external_id = ?",
            (kind, external_id)))

    def find_entities(self, name: str) -> list[dict]:
        """Every entity whose name, alias or handle is exactly `name`, ignoring case."""
        wanted = name.casefold()
        found = []
        # Matched in Python: SQLite's lower() only folds ASCII.
        for row in self._all("SELECT * FROM entities ORDER BY rowid"):
            entity = self._entity(row)
            names = [entity["canonical_name"], *entity["aliases"], *entity["handles"]]
            if any(str(item).casefold() == wanted for item in names):
                found.append(entity)
        return found

    def all_entities(self) -> list[dict]:
        return [self._entity(row) for row in
                self._all("SELECT * FROM entities WHERE merged_into IS NULL ORDER BY rowid")]

    def recent_subjects(self, limit: int) -> list[str]:
        """Entity ids with the most recently written claims, newest first."""
        rows = self._all("SELECT subject FROM propositions GROUP BY subject "
                         "ORDER BY MAX(rowid) DESC LIMIT ?", (limit,))
        return [row["subject"] for row in rows]

    def update_entity(self, entity_id: str, *, canonical_name: str | None = None,
                      aliases=(), handles=(), external_id: str | None = None) -> None:
        """Rename, add aliases and handles, or set the app's id."""
        with self.transaction() as db:
            entity = self.get_entity(entity_id)
            merged = {}
            for key, extra in (("aliases", aliases), ("handles", handles)):
                merged[key] = list(dict.fromkeys([*entity[key], *extra]))
            db.execute(
                "UPDATE entities SET canonical_name = ?, aliases = ?, handles = ?, "
                "external_id = ? WHERE id = ?",
                (canonical_name or entity["canonical_name"],
                 canonical_json(merged["aliases"]), canonical_json(merged["handles"]),
                 external_id or entity["external_id"], entity_id))

    # Trust and mentions

    def add_trusted_user(self, entity_id: str, trusted_id: str,
                         proposition_id: str) -> None:
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO trusted_users VALUES (?, ?, ?)",
                       (entity_id, trusted_id, proposition_id))

    def is_trusted(self, entity_id: str, trusted_id: str) -> bool:
        return self._one("SELECT 1 FROM trusted_users WHERE entity_id = ? AND "
                         "trusted_id = ?", (entity_id, trusted_id)) is not None

    def add_mention(self, proposition_id: str, entity_id: str, surface_form: str,
                    span: list) -> None:
        with self.transaction() as db:
            db.execute("INSERT OR IGNORE INTO mentions VALUES (?, ?, ?, ?)",
                       (proposition_id, entity_id, surface_form, canonical_json(span)))

    # Propositions and evidence

    def slot_rows(self, subject: str, predicate: str, slot: str) -> list[dict]:
        """Every claim about one fact slot, oldest first."""
        rows = self._all("SELECT * FROM propositions WHERE subject = ? AND "
                         "predicate = ? AND slot = ? ORDER BY rowid",
                         (subject, predicate, slot))
        for row in rows:
            row["object"] = json.loads(row["object"])
        return rows

    def current_claims(self, subject: str) -> list[dict]:
        """Per slot: the latest version's newest row, plus open challenges."""
        rows = self._all("SELECT * FROM propositions WHERE subject = ? AND "
                         "status IN ('active', 'conflicting') ORDER BY rowid", (subject,))
        latest, others = {}, []
        for row in rows:
            row["object"] = json.loads(row["object"])
            if row["version"] is None:
                others.append(row)
                continue
            key = (row["predicate"], row["slot"])
            if key not in latest or row["version"] >= latest[key]["version"]:
                latest[key] = row
        return [*latest.values(), *others]

    def update_proposition(self, proposition_id: str, *, status: str,
                           version: int | None, conflicts_with: str | None,
                           object: dict) -> None:
        with self.transaction() as db:
            db.execute("UPDATE propositions SET status = ?, version = ?, "
                       "conflicts_with = ?, object = ? WHERE id = ?",
                       (status, version, conflicts_with, canonical_json(object),
                        proposition_id))

    def add_proposition(self, *, subject: str, predicate: str, object_type: str,
                        object: dict, message_id: str, part: str, span_start: int,
                        span_end: int, certainty: str = "stated", status: str = "active",
                        slot: str = "", version: int | None = None,
                        provenance: dict | None = None, asserted_by: str | None = None,
                        observed_at: str | None = None, conflicts_with: str | None = None,
                        valid_from: str | None = None,
                        valid_from_precision: str | None = None,
                        valid_to: str | None = None,
                        valid_to_precision: str | None = None,
                        event_start: str | None = None,
                        event_start_precision: str | None = None,
                        event_end: str | None = None,
                        event_end_precision: str | None = None,
                        id: str | None = None) -> str:
        """Insert one claim. Dates are UTC strings; observed_at defaults to the message's."""
        values = dict(locals())
        values["id"] = id or uuid.uuid4().hex
        values["object"] = canonical_json(object)
        values["provenance"] = canonical_json(provenance or {})
        with self.transaction() as db:
            source = db.execute(
                "SELECT p.text, m.ts FROM message_parts AS p "
                "JOIN messages AS m ON m.id = p.message_id "
                "WHERE p.message_id = ? AND p.part = ?", (message_id, part)).fetchone()
            if source is None:
                raise ValueError(f"no stored text for {message_id} {part}")
            if not 0 <= span_start < span_end <= len(source["text"]):
                raise ValueError(f"span {span_start}:{span_end} is outside {message_id} {part}")
            values["observed_at"] = observed_at or source["ts"]
            db.execute(
                f"INSERT INTO propositions ({', '.join(PROPOSITION_COLUMNS)}) "
                f"VALUES ({', '.join(':' + c for c in PROPOSITION_COLUMNS)})",
                {column: values[column] for column in PROPOSITION_COLUMNS})
        return values["id"]

    def get_proposition(self, proposition_id: str) -> dict | None:
        row = self._one("SELECT * FROM propositions WHERE id = ?", (proposition_id,))
        if row:
            row["object"] = json.loads(row["object"])
            row["provenance"] = json.loads(row["provenance"])
        return row

    def all_propositions(self) -> list[dict]:
        """Every claim not retracted, with its source text, oldest first."""
        rows = self._all(
            "SELECT q.*, p.text AS source_text, p.author_role, p.author, m.ts, "
            "m.utc_offset FROM propositions AS q "
            "JOIN message_parts AS p ON p.message_id = q.message_id AND p.part = q.part "
            "JOIN messages AS m ON m.id = q.message_id "
            "WHERE q.status <> 'retracted' ORDER BY q.rowid")
        for row in rows:
            row["object"] = json.loads(row["object"])
            row["provenance"] = json.loads(row["provenance"])
        return rows

    def versions(self) -> dict[tuple, tuple]:
        """(subject, predicate, slot, version) -> (starts_at, ends_before)."""
        return {(r["subject"], r["predicate"], r["slot"], r["version"]):
                (r["starts_at"], r["ends_before"])
                for r in self._all("SELECT * FROM proposition_versions")}

    def all_mentions(self) -> list[dict]:
        return self._all("SELECT proposition_id, entity_id, span FROM mentions")

    def search_parts(self, query: str, limit: int) -> list[dict]:
        """Full-text hits over stored message text, best first."""
        return self._all(
            "SELECT p.message_id, p.part, p.author_role, p.author, p.text, m.ts, "
            "m.utc_offset, m.type FROM message_parts_fts AS f "
            "JOIN message_parts AS p ON p.id = f.rowid "
            "JOIN messages AS m ON m.id = p.message_id "
            "WHERE message_parts_fts MATCH ? ORDER BY f.rank, p.id DESC LIMIT ?",
            (query, limit))

    def all_parts(self) -> list[dict]:
        """Every stored text part with its message's time, oldest first."""
        return self._all(
            "SELECT p.message_id, p.part, p.author_role, p.author, p.text, m.ts, "
            "m.utc_offset, m.type, m.op FROM message_parts AS p "
            "JOIN messages AS m ON m.id = p.message_id ORDER BY p.id")

    # Forgetting

    def mask_part(self, message_id: str, part: str, text: str) -> None:
        """Replace a part's text. Triggers take the old words out of the index."""
        with self.transaction() as db:
            db.execute("UPDATE message_parts SET text = ? WHERE message_id = ? AND part = ?",
                       (text, message_id, part))

    def delete_propositions(self, ids: list[str]) -> None:
        with self.transaction() as db:
            db.executemany("DELETE FROM propositions WHERE id = ?", [(i,) for i in ids])

    def delete_unused_entity(self, entity_id: str) -> None:
        """Delete an entity that nothing refers to any more."""
        with self.transaction() as db:
            db.execute(
                "DELETE FROM entities WHERE id = :id "
                "AND NOT EXISTS (SELECT 1 FROM propositions "
                "WHERE subject = :id OR asserted_by = :id) "
                "AND NOT EXISTS (SELECT 1 FROM mentions WHERE entity_id = :id) "
                "AND NOT EXISTS (SELECT 1 FROM trusted_users "
                "WHERE entity_id = :id OR trusted_id = :id) "
                "AND NOT EXISTS (SELECT 1 FROM entities WHERE merged_into = :id)",
                {"id": entity_id})

    def scrub_entities(self, terms, mask: str) -> None:
        """Mask forgotten terms in the names of entities that must stay."""
        if not terms:
            return
        pattern = re.compile("|".join(map(re.escape, terms)), re.IGNORECASE)

        def clean(name):
            return pattern.sub(lambda m: mask * len(m.group()), str(name))

        with self.transaction() as db:
            for entity in self.all_entities():
                db.execute(
                    "UPDATE entities SET canonical_name = ?, aliases = ?, handles = ? "
                    "WHERE id = ?",
                    (clean(entity["canonical_name"]),
                     canonical_json([clean(a) for a in entity["aliases"]]),
                     canonical_json([clean(h) for h in entity["handles"]]), entity["id"]))

    def delete_mention(self, proposition_id: str, entity_id: str) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM mentions WHERE proposition_id = ? AND entity_id = ?",
                       (proposition_id, entity_id))

    def add_forget_record(self, message_id: str, ts: str) -> None:
        """That a forget happened, and nothing about what it was."""
        with self.transaction() as db:
            db.execute("INSERT INTO forget_records (id, message_id, created_at) "
                       "VALUES (?, ?, ?)", (uuid.uuid4().hex, message_id, ts))

    def get_evidence(self, proposition_id: str) -> dict | None:
        """The quoted span behind a proposition, with who wrote it and when."""
        row = self._one(
            "SELECT q.message_id, q.part, q.span_start, q.span_end, p.text, "
            "p.author_role, p.author, m.ts, m.utc_offset "
            "FROM propositions AS q "
            "JOIN message_parts AS p ON p.message_id = q.message_id AND p.part = q.part "
            "JOIN messages AS m ON m.id = q.message_id WHERE q.id = ?", (proposition_id,))
        if row:
            row["text"] = row["text"][row["span_start"]:row["span_end"]]
        return row
