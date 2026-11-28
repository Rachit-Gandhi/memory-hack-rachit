import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from memory import MemorySystem

CHAT = {"id": "m001", "ts": "2026-11-03T19:50:00+05:30", "type": "chat",
        "turns": [{"role": "user", "content": "My locker code word is zanzibar."},
                  {"role": "assistant", "content": "Noted."}]}
EVENT = {"id": "m002", "ts": "2026-11-03T20:25:00+05:30", "type": "event",
         "source": "inbound", "op": "add_message",
         "data": {"id": "s1", "channel": "#demo", "from": "@asha", "text": "Standup moved.",
                  "to": ["@a", "@b"], "meta": {"pinned": False, "count": 0},
                  "note": None, "empty": ""}}
TABLES = ["messages", "message_parts", "propositions", "entities", "trusted_users",
          "mentions", "derived_views", "derived_view_propositions", "forget_records"]


class StorageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.db"
        self.memory = self.open()
        self.memory.reset()
        self.store = self.memory.store

    def open(self):
        memory = MemorySystem(db_path=str(self.path), llm=lambda *a, **k: "{}")
        self.addCleanup(lambda: memory.store.close())
        return memory

    def count(self, table):
        db = sqlite3.connect(self.path)
        try:
            return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        finally:
            db.close()

    def fact(self, **extra):
        subject = self.store.add_entity("Asha Rao", "person", aliases=["Asha"],
                                        handles=["@asha"], external_id="p1")
        args = dict(subject=subject, predicate="preference", object_type="text",
                    object={"value": "zanzibar", "about": "locker"}, message_id="m001",
                    part="turns.0", span_start=23, span_end=31, version=1)
        args.update(extra)
        return subject, self.store.add_proposition(**args)

    def test_fresh_database_is_empty(self):
        for table in TABLES:
            self.assertEqual(self.count(table), 0, table)
        self.assertIsNone(self.store.now())

    def test_chat_is_stored_and_read_back(self):
        self.memory.add_message(CHAT)
        got = self.store.get_message("m001")
        self.assertEqual((got["id"], got["type"], got["ts"], got["utc_offset"]),
                         ("m001", "chat", "2026-11-03T14:20:00Z", "+05:30"))
        self.assertEqual([(p["part"], p["author_role"], p["text"]) for p in got["parts"]],
                         [("turns.0", "user", "My locker code word is zanzibar."),
                          ("turns.1", "assistant", "Noted.")])

    def test_event_values_become_parts(self):
        self.memory.add_message(EVENT)
        got = self.store.get_message("m002")
        self.assertEqual((got["source"], got["op"]), ("inbound", "add_message"))
        self.assertEqual({p["part"]: p["text"] for p in got["parts"]},
                         {"data.id": "s1", "data.channel": "#demo", "data.from": "@asha",
                          "data.text": "Standup moved.", "data.to.0": "@a",
                          "data.to.1": "@b", "data.meta.pinned": "false",
                          "data.meta.count": "0"})
        self.assertEqual({(p["author_role"], p["author"]) for p in got["parts"]},
                         {("other", "@asha")})

    def test_event_source_sets_author_role(self):
        cases = [("user", "user"), ("assistant", "assistant"), (None, "other")]
        for i, (source, role) in enumerate(cases):
            message = dict(EVENT, id=f"e{i}", source=source, data={"text": "hi"})
            self.memory.add_message(message)
            self.assertEqual(self.store.get_message(f"e{i}")["parts"][0]["author_role"], role)

    def test_now_is_latest_message_in_its_offset(self):
        self.memory.add_message(CHAT)
        self.memory.add_message(EVENT)
        self.assertEqual(self.store.now().isoformat(), "2026-11-03T20:25:00+05:30")

    def test_data_survives_reopen(self):
        self.memory.add_message(CHAT)
        self.store.close()
        self.assertEqual(self.open().store.get_message("m001")["id"], "m001")

    def test_reset_wipes_everything_and_store_still_works(self):
        self.memory.add_message(CHAT)
        self.fact()
        self.memory.reset()
        for table in TABLES:
            self.assertEqual(self.count(table), 0, table)
        self.assertIsNone(self.store.get_message("m001"))
        self.assertIsNone(self.store.now())
        for file in self.path.parent.iterdir():
            self.assertNotIn(b"zanzibar", file.read_bytes(), file.name)
        self.memory.add_message(CHAT)
        self.assertEqual(self.count("message_parts"), 2)

    def test_repeated_id_does_not_overwrite(self):
        self.memory.add_message(CHAT)
        changed = dict(CHAT, turns=[{"role": "user", "content": "different"}])
        self.assertFalse(self.store.add_message(changed))
        self.assertEqual(len(self.store.get_message("m001")["parts"]), 2)

    def test_failed_transaction_rolls_back(self):
        with self.assertRaises(RuntimeError):
            with self.store.transaction():
                self.store.add_message(CHAT)
                raise RuntimeError("boom")
        self.assertEqual(self.count("messages"), 0)
        self.assertEqual(self.count("message_parts"), 0)

    def test_full_text_search_finds_stored_text(self):
        self.memory.add_message(CHAT)
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        rows = db.execute("SELECT rowid FROM message_parts_fts WHERE message_parts_fts "
                          "MATCH 'zanzibar'").fetchall()
        self.assertEqual(len(rows), 1)

    def test_entity_lookup(self):
        self.memory.add_message(CHAT)
        subject, _ = self.fact()
        for name in ("asha rao", "ASHA", "@asha"):
            self.assertEqual([e["id"] for e in self.store.find_entities(name)], [subject])
        self.assertEqual(self.store.find_entities("Ash"), [])
        self.assertEqual(self.store.get_entity_by_external_id("person", "p1")["id"], subject)
        self.assertEqual(self.store.get_entity(subject)["aliases"], ["Asha"])

    def test_proposition_and_evidence(self):
        self.memory.add_message(CHAT)
        subject, pid = self.fact()
        got = self.store.get_proposition(pid)
        self.assertEqual(got["subject"], subject)
        self.assertEqual(got["object"], {"value": "zanzibar", "about": "locker"})
        self.assertEqual(got["observed_at"], "2026-11-03T14:20:00Z")
        evidence = self.store.get_evidence(pid)
        self.assertEqual((evidence["message_id"], evidence["part"], evidence["text"],
                          evidence["author_role"], evidence["ts"]),
                         ("m001", "turns.0", "zanzibar", "user", "2026-11-03T14:20:00Z"))
        db = sqlite3.connect(self.path)
        self.addCleanup(db.close)
        self.assertEqual(db.execute("SELECT object FROM propositions").fetchone()[0],
                         '{"about":"locker","value":"zanzibar"}')

    def test_bad_evidence_is_rejected(self):
        self.memory.add_message(CHAT)
        with self.assertRaises(ValueError):
            self.fact(span_end=999)
        self.assertEqual(self.count("propositions"), 0)
        with self.assertRaises((ValueError, sqlite3.IntegrityError)):
            self.store.add_proposition(
                subject="nobody", predicate="preference", object_type="text", object={},
                message_id="m001", part="turns.0", span_start=0, span_end=2, version=1)

    def test_usable_from_another_thread(self):
        errors = []

        def work():
            try:
                self.memory.add_message(CHAT)
            except Exception as error:
                errors.append(error)

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(self.count("messages"), 1)


if __name__ == "__main__":
    unittest.main()
