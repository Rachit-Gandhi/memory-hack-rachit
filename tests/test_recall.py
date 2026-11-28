import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from memory import MemorySystem

UNKNOWN = "I don't know. I have nothing in memory that answers this."


def tokens(messages):
    text = " ".join(m["content"] for m in messages)
    ascii_n = sum(ord(c) < 128 for c in text)
    return ascii_n // 4 + len(text) - ascii_n


class FakeLLM:
    def __init__(self):
        self.replies, self.calls, self.options = [], [], []

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        self.options.append(kwargs)
        reply = self.replies.pop(0) if self.replies else {}
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(messages)
        return reply if isinstance(reply, str) else json.dumps(reply)


def lines(messages):
    return [x for x in messages[-1]["content"].splitlines() if re.match(r"L\d+ \|", x)]


def cite(*needles, answer="Noted."):
    """Reply whose one claim cites every supplied line containing one of the needles."""
    def reply(messages):
        ids = [x.split(" |")[0] for x in lines(messages)
               if any(n in x for n in needles)]
        return {"known": True, "answer": answer, "claims": [{"text": answer, "cite": ids}]}
    return reply


def fact(quote, predicate, value, subject="user", part="turns.0", **extra):
    return dict(part=part, quote=quote, subject=subject, predicate=predicate,
                object={"value": value}, **{"certainty": "stated", **extra})


class RecallCase(unittest.TestCase):
    """Helpers only; the tests are in the subclasses."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "memory.db"
        self.llm = FakeLLM()
        self.memory = MemorySystem(db_path=str(self.path), llm=self.llm)
        self.addCleanup(self.memory.store.close)
        self.memory.reset()
        self.memory.recall_mode = "layered"
        self.n = 0

    def send(self, message, *replies):
        self.llm.replies = list(replies)
        self.n += 1
        ts = f"2026-11-03T{10 + self.n // 60:02d}:{self.n % 60:02d}:00+05:30"
        message = {"id": f"m{self.n:03d}", "ts": ts, **message}
        self.memory.add_message(message)
        return message["id"]

    def chat(self, text, *facts, reply="Noted.", forget=()):
        return self.send({"type": "chat", "turns": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": reply}]},
            {"facts": list(facts), "forget": list(forget)})

    def inbound(self, sender, text, *facts):
        return self.send({"type": "event", "source": "inbound", "op": "add_message",
                          "data": {"id": "s", "from": sender, "channel": "#c",
                                   "text": text}}, {"facts": list(facts)})

    def app(self, op, data):
        return self.send({"type": "event", "source": "inbound", "op": op, "data": data})

    def deadline(self, value, **extra):
        return self.chat(f"Deadline is {value}.", fact(
            f"Deadline is {value}", "deadline", value, "recon migration", **extra))

    def ask(self, question, answer=None, terms=()):
        self.llm.calls = []
        self.llm.replies = [{"terms": list(terms)}, answer or cite("|")]
        return self.memory.answer(question)

    def supplied(self):
        return lines(self.llm.calls[-1]) if len(self.llm.calls) == 2 else []

    def line(self, needle):
        found = [x for x in self.supplied() if needle in x]
        self.assertEqual(len(found), 1, self.supplied())
        return found[0]

    def label(self, needle):
        return self.line(needle).split("|")[1].strip()

    def assert_unknown(self, out):
        self.assertEqual((out["answer"], out["evidence"]), (UNKNOWN, []))

    def say(self, needle, answer):
        return cite(needle, answer=answer)


# TODO (later): compare RECALL_MODE=layered and matches on the dev questions:
# score, cited evidence, tokens used and false answers per mode.
class RecallTest(RecallCase):
    # 1. Basics and abstention

    def test_empty_memory_abstains_without_calls(self):
        self.assert_unknown(self.ask("What is my locker number?"))
        self.assertEqual(self.llm.calls, [])

    def test_answer_returns_the_cited_evidence(self):
        mid = self.chat("My locker number is 214.",
                        fact("locker number is 214", "locker_number", "214"))
        out = self.ask("What is my locker number?", cite("214", answer="214."))
        self.assertEqual(out["answer"], "214.")
        self.assertEqual(out["evidence"],
                         [{"message_id": mid, "text": "locker number is 214"}])
        self.assertEqual(len(self.llm.calls), 2)

    def test_answer_call_leaves_room_for_a_long_summary(self):
        self.deadline("12 December")
        self.llm.options = []
        self.ask("Summarise my week")
        self.assertEqual(self.llm.options[-1]["max_tokens"], 1500)

    def test_model_says_unknown(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        self.assert_unknown(self.ask("What is my sister's name?",
                                     {"known": False, "answer": "Priya",
                                      "claims": [{"text": "Priya", "cite": ["L1"]}]}))

    def test_missing_or_invented_citation_abstains(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        for ids in ([], ["L99"]):
            self.assert_unknown(self.ask("Locker?", {
                "known": True, "answer": "Noted.",
                "claims": [{"text": "Noted.", "cite": ids}]}))

    def test_bad_or_failed_answer_call_abstains_without_retry(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        for reply in ("not json", TimeoutError()):
            self.assert_unknown(self.ask("Locker?", reply))
            self.assertEqual(len(self.llm.calls), 2)

    def test_failed_expansion_still_answers(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        self.llm.calls = []
        self.llm.replies = [TimeoutError(), cite("214", answer="214.")]
        self.assertEqual(self.memory.answer("Locker number?")["answer"], "214.")

    # 2. Statuses

    def test_superseded_value_is_past(self):
        self.deadline("Nov 20")
        self.deadline("Nov 24")
        out = self.ask("When is the recon migration deadline?")
        self.assertEqual((self.label("deadline: Nov 20"), self.label("deadline: Nov 24")),
                         ("past", "current"))
        self.assertEqual({e["message_id"] for e in out["evidence"]}, {"m001", "m002"})

    def test_untrusted_change_is_unconfirmed(self):
        self.deadline("Nov 20")
        self.inbound("@nikhil", "Moves to Nov 24.", fact(
            "Nov 24", "deadline", "Nov 24", "recon migration", "data.text"))
        self.ask("recon migration deadline?")
        self.assertEqual((self.label("deadline: Nov 20"), self.label("deadline: Nov 24")),
                         ("current", "unconfirmed"))
        self.assertIn("@nikhil", self.line("deadline: Nov 24"))

    def test_tentative_and_hypothetical_are_labelled(self):
        self.deadline("Nov 24", certainty="tentative")
        self.deadline("Dec 1", certainty="hypothetical")
        self.ask("recon migration deadline?")
        self.assertEqual((self.label("deadline: Nov 24"), self.label("deadline: Dec 1")),
                         ("tentative", "hypothetical"))

    def test_ended_fact_is_past(self):
        self.chat("I lived in Pune until 2024.", fact(
            "lived in Pune", "home_city", "Pune", valid_to="2024"))
        self.ask("Where did I live? Pune?")
        self.assertEqual(self.label("Pune"), "past")

    def test_future_start_is_scheduled(self):
        self.chat("Gym is at 6.", fact("Gym is at 6", "gym_time", "06:00"))
        self.chat("From December gym is at 7.", fact(
            "gym is at 7", "gym_time", "07:00", valid_from="2026-12-01"))
        self.ask("gym time?")
        self.assertEqual((self.label("06:00"), self.label("07:00")),
                         ("current", "scheduled"))

    def test_cancelled_event_is_marked_on_every_line(self):
        self.app("add_event", {"id": "e1", "title": "Dinner",
                               "start": "2026-11-07T20:00:00+05:30"})
        self.app("cancel_event", {"id": "e1"})
        self.ask("What about dinner?")
        self.assertTrue(self.supplied())
        for row in self.supplied():
            self.assertIn("(cancelled)", row)

    def test_cancelled_status_on_a_person_marks_no_other_fact(self):
        self.app("add_person", {"id": "p1", "name": "Rohan Das", "slack": "@rohan"})
        for subject in ("user", "Rohan Das", "Kavya"):
            self.chat(f"Locker of {subject} is 214. Saturday dinner is cancelled.",
                      fact("is 214", "locker_number", "214", subject),
                      fact("dinner is cancelled", "status", "cancelled", subject))
        self.ask("locker and dinner status?")
        self.assertEqual(sum("status: cancelled" in x for x in self.supplied()), 3)
        for row in self.supplied():
            self.assertNotIn("(cancelled)", row)

    def test_cancelled_app_ticket_is_marked_on_every_line(self):
        self.app("add_task", {"key": "T-1", "title": "QA signoff", "status": "open"})
        self.app("update_task", {"key": "T-1", "status": "cancelled"})
        self.ask("QA signoff?")
        self.assertTrue(self.supplied())
        for row in self.supplied():
            self.assertIn("(cancelled)", row)

    # 3. Evidence

    def test_repeated_value_is_one_line_with_both_sources(self):
        self.deadline("Nov 20")
        self.deadline("Nov 20")
        out = self.ask("recon migration deadline?", cite("deadline"))
        self.line("deadline: Nov 20")
        self.assertEqual([e["message_id"] for e in out["evidence"]], ["m002", "m001"])

    def test_evidence_is_only_what_was_cited(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        self.chat("I like tea.", fact("like tea", "preference", "tea"))
        out = self.ask("locker and tea?", cite("tea"))
        self.assertEqual([e["message_id"] for e in out["evidence"]], ["m002"])

    # 4. Retrieval

    def test_expansion_words_find_a_paraphrase(self):
        self.memory.recall_mode = "matches"
        self.chat("Rohan said maybe coffee.", fact(
            "maybe coffee", "invite", "coffee", "Rohan", certainty="tentative"))
        self.assert_unknown(self.ask("Did anyone want to meet up?"))
        self.ask("Did anyone want to meet up?", terms=["coffee"])
        self.assertEqual(self.label("invite: coffee"), "tentative")

    def test_matches_mode_leaves_out_unrelated_facts(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        self.chat("I like tea.", fact("like tea", "preference", "tea"))
        for mode, expected in (("matches", False), ("layered", True)):
            self.memory.recall_mode = mode
            self.ask("What is my locker number?")
            self.assertEqual(any("tea" in x for x in self.supplied()), expected, mode)

    def test_date_word_selects_that_days_event(self):
        self.memory.recall_mode = "matches"
        self.app("add_event", {"id": "e1", "title": "Dentist",
                               "start": "2026-11-05T17:00:00+05:30"})
        self.app("add_event", {"id": "e2", "title": "Offsite",
                               "start": "2026-11-20T09:00:00+05:30"})
        self.ask("What is on Thursday?")
        self.assertTrue(any("Dentist" in x for x in self.supplied()))
        self.assertFalse(any("Offsite" in x for x in self.supplied()))

    def test_raw_text_is_found_when_no_fact_was_extracted(self):
        mid = self.inbound("@aman", "The staging credentials rotate at 2:30.")
        out = self.ask("When do staging credentials rotate?", cite("credentials"))
        self.assertEqual(self.label("credentials"), "text")
        self.assertIn("@aman", self.line("credentials"))
        self.assertEqual(out["evidence"][0]["message_id"], mid)

    def test_raw_text_without_an_author_is_recalled(self):
        self.app("add_doc", {"id": "d1", "title": "Runbook", "owner": "@deepa"})
        self.app("update_doc", {"id": "d1", "append": "Rotate the staging keys monthly."})
        self.ask("staging keys?")
        self.assertIn("someone else", self.line("Rotate"))

    def test_assistant_text_is_never_recalled(self):
        self.chat("Hello.", reply="Your locker is 999.")
        self.ask("Hello, locker?")
        self.assertTrue(any("Hello" in x for x in self.supplied()))
        self.assertFalse(any("999" in x for x in self.supplied()))

    def test_mode_comes_from_the_environment(self):
        for value, expected in (("matches", "matches"), ("nonsense", "layered")):
            with mock.patch.dict(os.environ, {"RECALL_MODE": value}):
                other = MemorySystem(db_path=str(self.path), llm=self.llm)
                self.addCleanup(other.store.close)
                self.assertEqual(other.recall_mode, expected)

    # Pass 5: the rest of a partly extracted part

    def test_unextracted_detail_in_the_same_part_is_found(self):
        self.chat("My locker number is 214. The spare key is under the blue pot.",
                  fact("locker number is 214", "locker_number", "214"))
        out = self.ask("Where is the spare key?", cite("blue pot"))
        row = self.line("blue pot")
        self.assertEqual(row.split("|")[1].strip(), "text")
        self.assertNotIn("214", row)
        self.assertEqual(out["evidence"], [
            {"message_id": "m001", "text": "The spare key is under the blue pot."}])

    def test_extracted_text_is_not_repeated_as_raw(self):
        self.chat("My locker number is 214.",
                  fact("locker number is 214", "locker_number", "214"))
        self.ask("locker number?")
        self.assertEqual(len(self.supplied()), 1)

    # Pass 5: app evidence names the record and field

    def test_ticket_evidence_names_record_and_field(self):
        self.app("add_task", {"key": "T-1", "title": "QA signoff", "status": "open"})
        self.app("update_task", {"key": "T-1", "status": "done"})
        out = self.ask("QA signoff status?", cite("status: done"))
        row = self.line("status: done")
        for needle in ("QA signoff", "T-1", "data.status"):
            self.assertIn(needle, row)
        self.assertEqual(out["evidence"], [
            {"message_id": "m002", "text": "data.key: T-1"},
            {"message_id": "m001", "text": "data.title: QA signoff"},
            {"message_id": "m002", "text": "data.status: done"}])

    def test_calendar_evidence_names_record_and_field(self):
        self.app("add_event", {"id": "e1", "title": "Dentist",
                               "start": "2026-11-05T17:00:00+05:30"})
        self.app("update_event", {"id": "e1", "start": "2026-11-06T18:00:00+05:30"})
        out = self.ask("When is the dentist?", cite("2026-11-06T18:00"))
        texts = [e["text"] for e in out["evidence"]]
        self.assertEqual(texts, ["data.id: e1", "data.title: Dentist",
                                 "data.start: 2026-11-06T18:00:00+05:30"])

    # Pass 5: claims must be supported by what they cite

    def dentist(self):
        self.app("add_event", {"id": "e1", "title": "Dentist",
                               "start": "2026-11-05T17:00:00+05:30"})

    def claim(self, text, **extra):
        def reply(messages):
            ids = [x.split(" |")[0] for x in lines(messages)]
            return {"known": True, "answer": text,
                    "claims": [{"text": text, "cite": ids, **extra}]}
        return reply

    def test_wrong_value_with_a_real_citation_never_reaches_the_answer(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        out = self.ask("locker number?", cite("214", answer="It is 999."))
        self.assertNotIn("999", out["answer"])

    def test_wrong_date_time_or_name_abstains(self):
        self.dentist()
        self.memory.store.add_entity("Rohan", "person")
        for text in ("The dentist is on Friday.", "The dentist is at 6 pm.",
                     "The dentist is on 5 December.", "You see Dr. Mehta at the dentist.",
                     "Rohan booked the dentist."):
            self.assert_unknown(self.ask("When is the dentist?", self.claim(text)))

    def test_same_date_in_other_words_is_accepted(self):
        self.dentist()
        text = "Your Dentist visit is on Thursday, 5th November 2026 at 5 pm."
        self.assertEqual(self.ask("When is the dentist?", self.claim(text))["answer"], text)

    def test_unsupported_answer_text_is_replaced_by_its_checked_claims(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        claims = [{"text": "Your locker is 214", "cite": ["L1"]},
                  {"text": "The number is 214.", "cite": ["L1"]}]
        out = self.ask("locker?", {"known": True, "claims": claims,
                                   "answer": "Your locker is 214, code 999."})
        self.assertEqual(out["answer"], "Your locker is 214. The number is 214.")
        self.assertEqual([e["message_id"] for e in out["evidence"]], ["m001"])
        self.assertIn("Answer replaced by its checked claims", out["trace"])

    def test_one_bad_claim_or_a_hidden_value_abstains(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        good = {"text": "Your locker is 214.", "cite": ["L1"]}
        for answer, claims in (
                ("Your locker is 214.", [good, {"text": "Also 999.", "cite": ["L1"]}]),
                ("Your locker is 214.", [{"text": "Your locker is 214.", "cite": []}]),
                ("Your locker is 214.", [])):
            self.assert_unknown(self.ask(
                "locker?", {"known": True, "answer": answer, "claims": claims}))

    def test_computed_claim_needs_its_inputs_in_cited_lines(self):
        self.dentist()
        text = "The dentist is in 2 days."
        good = self.claim(text, computed=True, inputs=["2026-11-05"])
        self.assertEqual(self.ask("How long until the dentist?", good)["answer"], text)
        for extra in ({}, {"computed": True, "inputs": []},
                      {"computed": True, "inputs": ["2026-12-25"]}):
            self.assert_unknown(self.ask("How long until the dentist?",
                                         self.claim(text, **extra)))

    def test_a_value_only_the_question_states_is_not_support(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        self.assert_unknown(self.ask("Is my locker number 999?",
                                     cite("214", answer="Yes, it is 999.")))

    def test_ordinary_words_and_list_numbers_are_accepted(self):
        self.memory.store.add_entity("Saturday dinner", "event")
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        text = "1. Your locker is 214 (L1), if you ask before dinner."
        self.assertNotEqual(self.ask("locker?", self.claim(text))["answer"], UNKNOWN)

    def test_today_comes_from_the_latest_message_and_can_be_counted_from(self):
        self.dentist()
        text = "The dentist is 2 days from today, Tue 2026-11-03."
        good = self.claim(text, computed=True, inputs=["2026-11-03", "2026-11-05"])
        self.assertEqual(self.ask("How long until the dentist?", good)["answer"], text)
        self.assertIn("Today: Tue 2026-11-03", self.llm.calls[-1][-1]["content"])

    def test_today_alone_cannot_support_a_computed_number(self):
        self.dentist()
        only_today = self.claim("The dentist is in 9 days.", computed=True,
                                inputs=["2026-11-03"])
        self.assert_unknown(self.ask("How long until the dentist?", only_today))

    def test_unconfirmed_deadline_is_reported_beside_the_current_one(self):
        self.deadline("Nov 20")
        self.inbound("@nikhil", "Moves to Nov 24.", fact(
            "Nov 24", "deadline", "Nov 24", "recon migration", "data.text"))
        out = self.ask("When is the recon migration deadline?",
                       cite("deadline: Nov 20", answer="The deadline is Nov 20."))
        self.assertTrue(out["answer"].startswith("The deadline is Nov 20."))
        self.assertRegex(out["answer"], r"Unconfirmed.*@nikhil.*Nov 24")
        self.assertEqual({e["message_id"] for e in out["evidence"]}, {"m001", "m002"})

    # 5. Trace and budget

    def test_trace_has_no_memory_content(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        out = self.ask("locker?", {"known": False})
        self.assertEqual(len(self.llm.calls), 2)
        self.assertNotIn("214", json.dumps(out["trace"]))

    def test_budget_holds_with_much_memory_and_a_long_question(self):
        for i in range(200):
            self.app("add_task", {"key": f"T-{i}", "title": "ledger " * 30,
                                  "status": "open"})
        out = self.ask("ledger status? " * 800, cite("status"))
        self.assertEqual(len(self.llm.calls), 2)
        self.assertLessEqual(sum(tokens(c) for c in self.llm.calls), 4000)
        self.assertLessEqual(len(out["evidence"]), 20)


if __name__ == "__main__":
    unittest.main()
