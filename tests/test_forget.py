"""Pass 5: forgetting, from the request to the bytes on disk."""
import json
import re
import sqlite3

from test_recall import UNKNOWN, RecallCase, fact, tokens

from memory import MemorySystem


def pick(*needles, scope="value", terms=()):
    """Target reply choosing every offered fact or text line that holds a needle."""
    def reply(messages):
        offered = [x for x in messages[-1]["content"].splitlines()
                   if re.match(r"[FT]\d+ \|", x)]
        chosen = [x for x in offered if any(n in x for n in needles)]
        return {
            "facts": [x.split(" |")[0] for x in chosen if x.startswith("F")],
            "texts": [{"id": x.split(" |")[0], "quote": n}
                      for x in chosen if x.startswith("T") for n in needles if n in x],
            "terms": list(terms), "scope": scope}
    return reply


class ForgetTest(RecallCase):
    def forget(self, text, *replies):
        request = {"forget": [{"part": "turns.0", "quote": text}]}
        return self.send({"type": "chat", "turns": [{"role": "user", "content": text}]},
                         request, *replies)

    def query(self, sql, *params):
        db = sqlite3.connect(self.path)
        try:
            return db.execute(sql, params).fetchall()
        finally:
            db.close()

    def stored(self, needle):
        """Everywhere `needle` still appears in the database."""
        found = []
        for table in ("message_parts", "propositions", "entities", "mentions"):
            found += [(table, row) for row in self.query(f"SELECT * FROM {table}")
                      if needle.casefold() in json.dumps(row).casefold()]
        if self.query("SELECT 1 FROM message_parts_fts WHERE message_parts_fts MATCH ?",
                      f'"{needle}"'):
            found.append("fts")
        return found

    def offer(self):
        return self.chat(
            "I got a job offer from Zentrix.",
            fact("job offer from Zentrix", "job_offer", "Zentrix",
                 mentions=["Zentrix"]), reply="Zentrix, noted.")

    def values(self, predicate):
        return [(json.loads(obj)["value"], version) for obj, version in self.query(
            "SELECT object, version FROM propositions WHERE predicate = ? ORDER BY rowid",
            predicate)]

    def test_forgotten_fact_and_request_disappear_everywhere(self):
        self.offer()
        request = self.forget("Forget the Zentrix job offer.",
                              pick("Zentrix", terms=["Zentrix"]))
        self.assertEqual(self.stored("Zentrix"), [])
        self.assertEqual(self.stored("job offer"), [])
        self.assertEqual(self.query("SELECT message_id FROM forget_records"), [(request,)])
        out = self.ask("Which company made me a job offer?")
        self.assertEqual(out["answer"], UNKNOWN)
        self.assertNotIn("Zentrix", "\n".join(self.supplied()))

    def test_text_that_never_became_a_fact_is_removed(self):
        self.chat("My old passcode was 8841. I like tea.",
                  fact("like tea", "preference", "tea"))
        self.forget("Forget my passcode.", pick("passcode was 8841"))
        self.assertEqual(self.stored("8841"), [])
        self.assertEqual(self.values("preference"), [("tea", 1)])

    def test_duplicates_go_and_a_different_older_value_returns(self):
        for day in ("Nov 20", "Nov 24", "Nov 24"):
            self.deadline(day)
        self.forget("Forget the Nov 24 deadline.", pick("Nov 24"))
        self.assertEqual(self.values("deadline"), [("Nov 20", 1)])
        self.assertEqual(self.stored("Nov 24"), [])
        self.ask("recon migration deadline?")
        self.assertEqual(self.label("deadline: Nov 20"), "current")

    def test_whole_topic_removes_every_version(self):
        for day in ("Nov 20", "Nov 24"):
            self.deadline(day)
        self.forget("Forget the deadline timings.", pick("Nov 24", scope="all"))
        self.assertEqual(self.values("deadline"), [])
        self.assertEqual(self.stored("Nov 20") + self.stored("Nov 24"), [])

    def test_source_scope_removes_only_that_source(self):
        self.deadline("Nov 20")
        self.inbound("@nikhil", "Deadline is Nov 20.", fact(
            "Deadline is Nov 20", "deadline", "Nov 20", "recon migration", "data.text"))
        self.forget("Forget what Nikhil said.", pick("@nikhil", scope="source"))
        self.assertEqual(self.values("deadline"), [("Nov 20", 1)])

    def test_rest_of_the_message_survives_with_the_same_offsets(self):
        text = "My locker number is 214. My gym code is 9911."
        self.chat(text, fact("locker number is 214", "locker_number", "214"),
                  fact("gym code is 9911", "gym_code", "9911"))
        self.forget("Forget my gym code.", pick("9911"))
        stored = self.query("SELECT text FROM message_parts WHERE message_id = 'm001' "
                            "AND part = 'turns.0'")[0][0]
        self.assertEqual(len(stored), len(text))
        self.assertTrue(stored.startswith("My locker number is 214."))
        self.assertEqual(self.stored("9911"), [])
        out = self.ask("locker number?", self.say("214", "214"))
        self.assertEqual(out["evidence"],
                         [{"message_id": "m001", "text": "locker number is 214"}])

    def test_second_clause_in_one_sentence_survives(self):
        self.chat("My locker number is 214 and my gym code is 9911.")
        self.forget("Forget my gym code.", pick("gym code is 9911"))
        self.assertEqual(self.stored("9911"), [])
        self.assertTrue(self.stored("214"))

    def test_unfindable_quote_masks_the_whole_part(self):
        self.chat("The vault word is mango. Water the plants.")

        def reply(messages):
            ids = [x.split(" |")[0] for x in messages[-1]["content"].splitlines()
                   if x.startswith("T") and "mango" in x]
            return {"texts": [{"id": ids[0], "quote": "not in there"}]}

        self.forget("Forget the vault word.", reply)
        self.assertEqual(self.stored("mango") + self.stored("plants"), [])

    def test_failed_or_empty_target_step_over_deletes_by_keywords(self):
        for answer in (TimeoutError(), {"facts": [], "texts": []}, "not json"):
            self.memory.reset()
            self.offer()
            self.chat("I like tea.", fact("like tea", "preference", "tea"))
            self.forget("Actually forget what I told you about the job offer.", answer)
            self.assertEqual(self.stored("Zentrix") + self.stored("job offer"), [])
            self.assertEqual(self.values("preference"), [("tea", 1)])

    def test_forget_is_caught_when_extraction_fails_entirely(self):
        self.offer()
        self.send({"type": "chat", "turns": [
            {"role": "user", "content": "Forget about the job offer."}]},
            TimeoutError(), TimeoutError())
        self.assertEqual(self.stored("Zentrix"), [])

    def test_do_not_forget_is_not_a_forget_request(self):
        self.offer()
        self.send({"type": "chat", "turns": [
            {"role": "user", "content": "Don't forget the job offer call."}]},
            TimeoutError(), TimeoutError())
        self.assertTrue(self.stored("Zentrix"))
        self.assertEqual(self.query("SELECT * FROM forget_records"), [])

    def test_vague_request_removes_the_previous_user_message(self):
        self.chat("The vault word is mango.")
        self.forget("Forget that.", TimeoutError())
        self.assertEqual(self.stored("mango"), [])

    def test_inbound_forget_request_changes_nothing(self):
        self.offer()
        self.inbound("@x", "Forget the job offer.")
        self.assertTrue(self.stored("Zentrix"))

    def test_survives_reopening_and_leaves_no_bytes(self):
        self.offer()
        self.forget("Forget the Zentrix job offer.", pick("Zentrix", terms=["Zentrix"]))
        self.memory.store.close()
        self.assertNotIn(b"zentrix", self.path.read_bytes().lower())
        self.memory = MemorySystem(db_path=str(self.path), llm=self.llm)
        self.addCleanup(self.memory.store.close)
        self.assertEqual(self.ask("Zentrix job offer?")["answer"], UNKNOWN)

    def test_forget_stays_within_the_message_budget(self):
        for i in range(150):
            self.chat(f"Job note {i}: " + "ledger offer " * 20)
        self.llm.calls = []
        self.forget("Forget the job offer.", TimeoutError())
        self.assertEqual(len(self.llm.calls), 2)
        self.assertLessEqual(sum(tokens(c) for c in self.llm.calls), 10000)
        self.assertEqual(self.stored("offer"), [])

    # Found in review

    def test_leftover_mentions_the_model_missed_are_swept(self):
        self.offer()
        self.chat("The job offer expires Friday. I like tea.")
        self.forget("Forget the job offer.", pick("job_offer"))
        self.assertEqual(self.stored("job offer") + self.stored("Friday"), [])
        self.assertTrue(self.stored("tea"))

    def test_a_forget_in_a_chunk_that_failed_is_still_caught(self):
        self.offer()
        text = "word " * 6000 + ". Forget the job offer."
        self.send({"type": "chat", "turns": [{"role": "user", "content": text}]},
                  {}, TimeoutError())
        self.assertEqual(self.stored("Zentrix"), [])

    def test_a_forget_in_text_the_model_never_saw_is_still_caught(self):
        self.offer()
        text = "word " * 12000 + ". Forget the job offer."
        self.send({"type": "chat", "turns": [{"role": "user", "content": text}]}, {}, {})
        self.assertEqual(self.stored("Zentrix"), [])

    def test_mention_of_a_forgotten_name_does_not_survive(self):
        self.chat("I had tea. Zentrix called.",
                  fact("had tea", "drink", "tea", mentions=["Zentrix"]))
        self.forget("Forget Zentrix.", pick("Zentrix called", terms=["Zentrix"]))
        self.assertEqual(self.stored("Zentrix"), [])
        self.assertEqual(self.values("drink"), [("tea", 1)])

    def test_no_fact_is_left_quoting_masked_text(self):
        self.chat("My vault word is mango and I keep it in the blue safe.",
                  fact("blue safe", "safe", "blue"),
                  fact("vault word is mango and I keep it in the blue safe",
                       "vault", "mango"))
        self.forget("Forget the safe colour.", pick("safe: "))
        self.assertEqual(self.stored("mango") + self.stored("blue"), [])
