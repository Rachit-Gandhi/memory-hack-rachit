import unittest
from datetime import datetime

from act import (
    ALLOWED_MODEL,
    APP_ORDER,
    MAX_CALLS,
    MAX_INPUT_TOKENS,
    MAX_TOTAL_TOKENS,
    RunState,
    approx_tokens,
    billable_text,
    build_instruction,
    parse_choice,
    stop_reply,
    tools_for,
    world_error,
    write_prerequisites,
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

    def test_an_unknown_outcome_blocks_that_tool(self):
        self.state.begin_write("calendar_create_event", self.first)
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


class InstructionTests(unittest.TestCase):
    def test_instruction_gives_the_day_the_later_wins_rule_and_the_memory(self):
        text = build_instruction(datetime.fromisoformat("2026-11-10T22:30:00+05:30"),
                                 ["L1 | current | greeting | Hello {name}"])
        self.assertIn("Tue 2026-11-10", text)
        self.assertIn("22:30", text)
        self.assertIn("said later", text)
        self.assertIn("Hello {name}", text)

    def test_rejected_calls_keep_the_world_error(self):
        self.assertEqual(world_error(400, {"error": "end must be after start"}),
                         "end must be after start")
        self.assertIsNone(world_error(200, {"result": []}))
        self.assertIsNone(world_error(503, {"error": "busy"}))


if __name__ == "__main__":
    unittest.main()
