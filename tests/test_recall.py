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
        self.replies, self.calls = [], []

    def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        reply = self.replies.pop(0) if self.replies else {}
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(messages)
        return reply if isinstance(reply, str) else json.dumps(reply)


def lines(messages):
    return [x for x in messages[-1]["content"].splitlines() if re.match(r"L\d+ \|", x)]


def cite(*needles, answer="Answer."):
    """Reply that cites every supplied line containing one of the needles."""
    def reply(messages):
        ids = [x.split(" |")[0] for x in lines(messages)
               if any(n in x for n in needles)]
        return {"known": True, "answer": answer, "cite": ids}
    return reply


def fact(quote, predicate, value, subject="user", part="turns.0", **extra):
    return dict(part=part, quote=quote, subject=subject, predicate=predicate,
                object={"value": value}, **{"certainty": "stated", **extra})


# TODO (later): compare RECALL_MODE=layered and matches on the dev questions:
# score, cited evidence, tokens used and false answers per mode.
class RecallTest(unittest.TestCase):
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

    def test_model_says_unknown(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        self.assert_unknown(self.ask("What is my sister's name?",
                                     {"known": False, "answer": "Priya", "cite": ["L1"]}))

    def test_missing_or_invented_citation_abstains(self):
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        for ids in ([], ["L99"]):
            self.assert_unknown(self.ask(
                "Locker?", {"known": True, "answer": "999", "cite": ids}))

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

    # 5. Hiding and budget

    def test_forget_request_text_is_hidden(self):
        text = "Forget the Zentrix offer."
        self.chat(text, forget=[{"part": "turns.0", "quote": text}])
        self.chat("My locker number is 214.", fact("214", "locker_number", "214"))
        out = self.ask("Zentrix offer? Locker?")
        self.assertTrue(any("214" in x for x in self.supplied()))
        self.assertNotIn("Zentrix", "\n".join(self.supplied()))
        self.assertNotIn("Zentrix", json.dumps(out["evidence"]))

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
