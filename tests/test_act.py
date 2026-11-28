import json
import unittest
from datetime import datetime

from act import (
    ALLOWED_MODEL,
    APP_ORDER,
    MAX_CALLS,
    MAX_INPUT_TOKENS,
    MAX_TOTAL_TOKENS,
    REMINDER,
    RunState,
    approx_tokens,
    billable_text,
    build_instruction,
    final_reply,
    fit_messages,
    input_limit,
    needs_reminder,
    parse_choice,
    running_low,
    stop_reply,
    tools_for,
    with_countdown,
    world_error,
    write_prerequisites,
    write_schemas,
)


class ActPlanningTests(unittest.TestCase):
    def test_fixed_runtime_limits_and_model(self):
        self.assertEqual((MAX_CALLS, MAX_INPUT_TOKENS, MAX_TOTAL_TOKENS),
                         (12, 8_000, 60_000))
        self.assertEqual(ALLOWED_MODEL, "deepseek/deepseek-v4.1-flash")

    def test_billable_payload_counts_tool_args_schemas_and_transcript(self):
        request = {
            "messages": [
                {"role": "user", "content": "question", "name": "u"},
                {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function",
                 "function": {"name": "calendar_list_events", "arguments": "{}"}}]},
            ],
            "tools": [{"type": "function", "function": {"name": "calendar_list_events"}}],
            "tool_choice": "auto",
        }
        text = billable_text(request)
        self.assertIn("question", text)
        self.assertIn("calendar_list_events", text)
        self.assertIn('"arguments": "{}"', text)
        self.assertGreater(approx_tokens(text), 1)

    def test_write_requires_successful_same_family_read(self):
        self.assertEqual(write_prerequisites("calendar_update_event"),
                         {"calendar_get_event", "calendar_list_events"})


class WriteGuardTests(unittest.TestCase):
    def setUp(self):
        self.state = RunState(set(), 0.0, "http://world")
        self.first = {"title": "Gym", "start": "2026-11-09T19:00:00+05:30"}
        self.second = {"title": "Gym", "start": "2026-11-10T19:00:00+05:30"}

    def test_one_tool_can_write_different_things(self):
        self.assertIsNone(self.state.begin_write("calendar_create_event", self.first))
        self.state.end_write("calendar_create_event", self.first, "confirmed")
        self.assertIsNone(self.state.begin_write("calendar_create_event", self.second))

    def test_the_same_write_is_never_sent_twice(self):
        self.state.begin_write("calendar_create_event", self.first)
        self.state.end_write("calendar_create_event", self.first, "confirmed")
        again = dict(reversed(list(self.first.items())))
        self.assertIn("already", self.state.begin_write("calendar_create_event", again))

    def test_a_rejected_write_can_be_corrected(self):
        self.state.begin_write("calendar_create_event", self.first)
        self.state.end_write("calendar_create_event", self.first, "rejected")
        self.assertIsNone(self.state.begin_write("calendar_create_event", self.first))

    def test_writes_sent_together_do_not_block_each_other(self):
        self.assertIsNone(self.state.begin_write("calendar_create_event", self.first))
        self.assertIsNone(self.state.begin_write("calendar_create_event", self.second))
        self.assertIn("already", self.state.begin_write("calendar_create_event", self.first))

    def test_an_unknown_outcome_blocks_that_tool(self):
        self.state.begin_write("calendar_create_event", self.first)
        self.state.end_write("calendar_create_event", self.first, "unknown")
        self.assertIn("unknown", self.state.begin_write("calendar_create_event", self.second))

    def test_stop_reply_reports_what_was_done_and_what_is_unsure(self):
        self.state.begin_write("calendar_create_event", self.first)
        self.state.end_write("calendar_create_event", self.first, "confirmed")
        self.state.begin_write("slack_send_message", {"to": "@a", "text": "hi"})
        reply = stop_reply("The action timed out.", self.state)
        self.assertIn("Completed before stopping: calendar_create_event", reply)
        self.assertIn("could not be confirmed", reply)


class ToolChoiceTests(unittest.TestCase):
    offered = ["calendar_list_events", "calendar_create_event", "slack_send_message",
               "slack_search_messages", "contacts_lookup"]

    def test_the_model_reply_picks_apps_and_writing(self):
        self.assertEqual(parse_choice('{"apps":["slack"],"write":true}'),
                         (["slack", "contacts"], True))
        self.assertEqual(parse_choice('```json\n{"apps":["tasks","calendar"],"write":false}\n```'),
                         (["calendar", "tasks", "contacts"], False))

    def test_an_unusable_reply_reads_every_app_and_writes_nothing(self):
        for reply in ("", "not json", '{"apps":[],"write":true}', '{"apps":["bank"]}',
                      '{"apps":"slack","write":true}'):
            self.assertEqual(parse_choice(reply), (list(APP_ORDER), False), reply)

    def test_writing_must_be_said_plainly(self):
        self.assertFalse(parse_choice('{"apps":["slack"],"write":"false"}')[1])

    def test_write_tools_load_only_for_writing_jobs(self):
        self.assertEqual(tools_for(self.offered, False),
                         ["calendar_list_events", "slack_search_messages", "contacts_lookup"])
        self.assertEqual(tools_for(self.offered, True), self.offered)


class FitTests(unittest.TestCase):
    """A request over the per-call cap loses whole items from the oldest tool results."""

    @staticmethod
    def result(call, items):
        return {"role": "tool", "tool_call_id": call, "content": json.dumps({"result": items})}

    def items(self, prefix, n):
        return [{"id": f"{prefix}{i}", "ts": f"2026-11-{i + 1:02d}T10:00:00+05:30",
                 "text": "word " * 100} for i in range(n)]

    def size(self, messages, tools=None):
        return approx_tokens(billable_text({"messages": messages, "tools": tools}))

    def test_a_request_that_fits_is_unchanged(self):
        messages = [{"role": "user", "content": "hi"}, self.result("a", self.items("a", 2))]
        self.assertEqual(fit_messages(messages, None, 8000), messages)

    def test_oldest_result_loses_its_oldest_items_first(self):
        messages = [{"role": "user", "content": "job"},
                    self.result("a", self.items("a", 10)), self.result("b", self.items("b", 10))]
        original = json.dumps(messages)
        fitted = fit_messages(messages, None, 2000)
        self.assertLessEqual(self.size(fitted), 2000)
        first, second = (json.loads(m["content"]) for m in fitted[1:])
        kept = [item["id"] for item in first["result"]]
        self.assertEqual(kept, [f"a{i}" for i in range(10 - len(kept), 10)])
        self.assertIn("shortened", first["note"])
        self.assertEqual(len(second["result"]), 10)
        self.assertNotIn("note", second)
        self.assertEqual(json.dumps(messages), original)

    def test_items_without_a_time_are_dropped_from_the_end(self):
        events = [{"id": f"e{i}", "title": "word " * 100} for i in range(10)]
        fitted = fit_messages([self.result("a", events)], None, 600)
        kept = [item["id"] for item in json.loads(fitted[0]["content"])["result"]]
        self.assertEqual(kept, [f"e{i}" for i in range(len(kept))])

    def test_a_result_with_no_list_is_removed_when_nothing_else_helps(self):
        messages = [{"role": "tool", "tool_call_id": "a",
                     "content": json.dumps({"body": "word " * 2000})}]
        fitted = fit_messages(messages, None, 200)
        self.assertLessEqual(self.size(fitted), 200)
        self.assertIn("removed", fitted[0]["content"])
        self.assertEqual(fitted[0]["tool_call_id"], "a")

    def test_tool_schemas_count_towards_the_cap(self):
        tools = [{"type": "function", "function": {"name": "x", "description": "word " * 400}}]
        fitted = fit_messages([self.result("a", self.items("a", 5))], tools, 900)
        self.assertLessEqual(self.size(fitted, tools), 900)


class CountdownTests(unittest.TestCase):
    @staticmethod
    def messages(content="Base rules.", role="system"):
        return [{"role": role, "content": content}, {"role": "user", "content": "job"},
                {"role": "assistant", "tool_calls": [{"id": "c1"}]},
                {"role": "tool", "tool_call_id": "c1", "content": "{}"}]

    def line(self, call):
        return with_countdown(self.messages(), call)[0]["content"].removeprefix("Base rules.")

    def test_every_agent_call_says_how_many_calls_remain_including_this_one(self):
        self.assertEqual(self.line(1), "\n\nModel calls remaining, including this one: 11.")
        self.assertEqual(self.line(7), "\n\nModel calls remaining, including this one: 5.")

    def test_from_the_eighth_call_it_says_to_stop_reading_and_act(self):
        for call, left in ((8, 4), (11, 1)):
            self.assertEqual(
                self.line(call),
                f"\n\nModel calls remaining, including this one: {left}. Stop reading now: "
                "make the writes the job needs with what you have, then reply. The rules above "
                "still apply: do not make any change that is unsafe or ambiguous.")

    def test_the_callers_messages_are_not_changed_and_order_is_kept(self):
        original = self.messages()
        sent = with_countdown(original, 8)
        self.assertEqual(original, self.messages())
        self.assertEqual(sent[1:], original[1:])

    def test_list_content_and_the_developer_role_are_handled(self):
        parts = [{"type": "text", "text": "Base rules."}]
        original = self.messages(list(parts), "developer")
        sent = with_countdown(original, 2)
        self.assertEqual(original[0]["content"], parts)
        self.assertEqual(sent[0]["content"][0], parts[0])
        self.assertEqual(sent[0]["content"][1]["type"], "text")
        self.assertIn("including this one: 10.", billable_text({"messages": sent}))

    def test_the_line_counts_towards_the_input_cap(self):
        messages = self.messages()
        limit = approx_tokens(billable_text({"messages": messages, "tools": None}))
        fitted = fit_messages(with_countdown(messages, 8), None, limit)
        self.assertIn("removed to fit", fitted[-1]["content"])


class RunningLowTests(unittest.TestCase):
    """Near the end of a job, code offers write tools only."""

    def test_low_from_the_eighth_agent_call(self):
        self.assertFalse(running_low(7, 0))
        self.assertTrue(running_low(8, 0))

    def test_low_when_fewer_than_three_full_requests_of_tokens_remain(self):
        self.assertFalse(running_low(2, MAX_TOTAL_TOKENS - 3 * MAX_INPUT_TOKENS))
        self.assertTrue(running_low(2, MAX_TOTAL_TOKENS - 3 * MAX_INPUT_TOKENS + 1))

    def test_low_requests_are_smaller_so_a_write_and_a_reply_both_fit(self):
        self.assertEqual(input_limit(False, 0), MAX_INPUT_TOKENS - 100)
        spent = 42_000
        first = input_limit(True, spent)
        second = input_limit(True, spent + first)
        self.assertLessEqual(spent + first + second, MAX_TOTAL_TOKENS)
        self.assertGreaterEqual(second, 3_000)

    def test_only_write_schemas_are_kept(self):
        tools = [{"type": "function", "function": {"name": name}} for name in
                 ("slack_read_messages", "slack_send_message", "contacts_lookup")]
        self.assertEqual([t["function"]["name"] for t in write_schemas(tools)],
                         ["slack_send_message"])

    def test_reads_are_refused_once_low_even_if_asked_for(self):
        state = RunState({"slack_read_messages", "slack_send_message"}, 0.0, "http://world")
        self.assertIsNone(state.refusal("slack_read_messages"))
        state.writes_only = True
        self.assertIn("make the writes", state.refusal("slack_read_messages"))
        state.reads_succeeded.add("slack_read_messages")
        self.assertIsNone(state.refusal("slack_send_message"))
        self.assertIn("scope", state.refusal("email_send"))

    def test_the_countdown_says_to_stop_when_tokens_run_low(self):
        messages = [{"role": "system", "content": "Base."}]
        self.assertIn("Stop reading now", with_countdown(messages, 3, True)[0]["content"])


class NoWriteTests(unittest.TestCase):
    """A job that should write gets one reminder, and never claims a write that is not there."""

    def setUp(self):
        self.state = RunState(set(), 0.0, "http://world")

    def test_a_writing_job_with_no_write_is_reminded_while_calls_remain(self):
        self.assertTrue(needs_reminder(True, self.state, 5))
        self.assertFalse(needs_reminder(False, self.state, 5))
        self.assertFalse(needs_reminder(True, self.state, MAX_CALLS))

    def test_no_reminder_after_a_write_or_an_unknown_outcome(self):
        for outcome in ("confirmed", "unknown"):
            state = RunState(set(), 0.0, "http://world")
            state.begin_write("slack_send_message", {"text": "hi"})
            state.end_write("slack_send_message", {"text": "hi"}, outcome)
            self.assertFalse(needs_reminder(True, state, 5), outcome)

    def test_the_reminder_allows_holding_back(self):
        for phrase in ("Nothing has been sent or changed", "holding back is right",
                       "do not write", "unless a write tool returned success"):
            self.assertIn(phrase, REMINDER)

    def test_a_reply_without_any_write_starts_by_saying_so(self):
        self.assertEqual(final_reply("Done - message sent.", self.state),
                         "No changes were made. Done - message sent.")
        self.assertEqual(final_reply("", self.state),
                         "No changes were made. I could not confirm a completed action.")

    def test_a_confirmed_write_leaves_the_reply_alone(self):
        self.state.begin_write("slack_send_message", {"text": "hi"})
        self.state.end_write("slack_send_message", {"text": "hi"}, "confirmed")
        self.assertEqual(final_reply("Sent.", self.state), "Sent.")

    def test_an_unknown_outcome_is_not_called_no_change(self):
        self.state.begin_write("slack_send_message", {"text": "hi"})
        self.state.end_write("slack_send_message", {"text": "hi"}, "unknown")
        reply = final_reply("Sent.", self.state)
        self.assertNotIn("No changes were made", reply)
        self.assertIn("could not be confirmed", reply)

    def test_instruction_says_only_a_write_tool_changes_anything(self):
        text = build_instruction(None, [], writers=["slack_send_message", "reminders_create"])
        self.assertIn("Write tools in this job: slack_send_message, reminders_create", text)
        self.assertIn("writing a message in your reply does not send it", text)
        self.assertIn("a few reads are enough", text)
        self.assertIn("This job has no write tools", build_instruction(None, []))


class InstructionTests(unittest.TestCase):
    def test_instruction_gives_the_day_the_later_wins_rule_and_the_memory(self):
        text = build_instruction(datetime.fromisoformat("2026-11-10T22:30:00+05:30"),
                                 ["L1 | current | greeting | Hello {name}"])
        self.assertIn("Tue 2026-11-10", text)
        self.assertIn("22:30", text)
        self.assertIn("said later", text)
        self.assertIn("Hello {name}", text)

    def test_instruction_says_how_to_act_when_nobody_will_answer(self):
        text = build_instruction(None, [])
        for rule in ("Nobody can answer questions",
                     "What the job states is true, unless memory shows it was cancelled or changed",
                     "Do every part that is safe",
                     "schedule the message or set a reminder"):
            self.assertIn(rule, text)

    def test_instruction_checks_every_date_against_memory(self):
        self.assertIn("Before booking each date, check it against the flights and commitments",
                      build_instruction(None, []))

    def test_instruction_names_the_users_own_handles(self):
        text = build_instruction(None, [], ["@sam", "sam@corp.example"])
        self.assertIn("The user's own handles: @sam, sam@corp.example", text)
        self.assertNotIn("own handles", build_instruction(None, []))

    def test_rejected_calls_keep_the_world_error(self):
        self.assertEqual(world_error(400, {"error": "end must be after start"}),
                         "end must be after start")
        self.assertIsNone(world_error(200, {"result": []}))
        self.assertIsNone(world_error(503, {"error": "busy"}))


if __name__ == "__main__":
    unittest.main()
