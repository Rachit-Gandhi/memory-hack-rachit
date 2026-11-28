import unittest

from act import (
    MAX_CALLS, MAX_INPUT_TOKENS, MAX_TOTAL_TOKENS, ALLOWED_MODEL,
    approx_tokens, billable_text, select_apps, select_tools, write_prerequisites,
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

    def test_selects_only_relevant_app_families(self):
        self.assertEqual(select_apps("Move my calendar meeting and email Rina"),
                         ["calendar", "email", "contacts"])
        self.assertEqual(select_apps("Update the PAY ticket"), ["tasks"])
        self.assertEqual(select_apps("Do the thing"), [])

    def test_tool_selection_omits_unrequested_writes(self):
        self.assertEqual(set(select_tools("Find the calendar event")),
                         {"calendar_list_events", "calendar_get_event"})
        selected = set(select_tools("Move my calendar meeting"))
        self.assertIn("calendar_update_event", selected)
        self.assertNotIn("calendar_cancel_event", selected)
        self.assertNotIn("email_send", selected)

    def test_scheduling_a_slack_message_does_not_select_calendar(self):
        selected = set(select_tools("Schedule a Slack message to @maya"))
        self.assertNotIn("calendar_create_event", selected)
        self.assertIn("slack_schedule_message", selected)
        self.assertNotIn("slack_send_message", selected)

    def test_write_requires_successful_same_family_read(self):
        self.assertEqual(write_prerequisites("calendar_update_event"),
                         {"calendar_get_event", "calendar_list_events"})

    def test_cancellation_keeps_rsvp_and_event_cancel_distinct(self):
        decline = set(select_tools("Decline the calendar invitation"))
        self.assertIn("calendar_respond", decline)
        self.assertNotIn("calendar_cancel_event", decline)
        ambiguous_cancel = set(select_tools("Cancel the calendar meeting"))
        self.assertIn("calendar_respond", ambiguous_cancel)
        self.assertIn("calendar_cancel_event", ambiguous_cancel)
        cancel_invite = set(select_tools("Cancel the calendar invitation"))
        self.assertIn("calendar_respond", cancel_invite)
        self.assertNotIn("calendar_cancel_event", cancel_invite)
        cancel_for_all = set(select_tools("Cancel the calendar meeting for everyone"))
        self.assertIn("calendar_cancel_event", cancel_for_all)
        self.assertNotIn("calendar_respond", cancel_for_all)

    def test_read_requests_do_not_expose_send_tools(self):
        self.assertNotIn("email_send", select_tools("Search my email for the travel receipt"))
        self.assertNotIn("slack_send_message", select_tools("Search Slack for the launch update"))


if __name__ == "__main__":
    unittest.main()
