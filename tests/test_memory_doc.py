"""MEMORY.md is read by the judges: it must not drift from what the code does."""
import unittest
from pathlib import Path

import act
import extract

TEXT = " ".join((Path(__file__).resolve().parent.parent / "MEMORY.md").read_text().split())


class MemoryDocTest(unittest.TestCase):
    def says(self, *phrases):
        for phrase in phrases:
            self.assertIn(phrase, TEXT)

    def test_discarding_names_what_is_still_kept(self):
        self.says("raw message text is kept until the user asks to forget it")

    def test_injected_text_is_not_overclaimed(self):
        self.assertNotIn("are never followed", TEXT)
        self.says("the prompts tell the model to treat", "not a guarantee")

    def test_trust_includes_the_colleague_rule(self):
        self.says("explicit change from a colleague", "`@handle`", "email domain",
                  "including a value the user set")

    def test_ingestion_has_two_calls_in_total(self):
        self.assertNotIn("one additional selection call", TEXT)
        self.says("two model calls per message in total", f"{extract.PER_CALL:,}",
                  f"{extract.TOTAL:,}")

    def test_actions_match_the_runner(self):
        self.says("One model call", "read-only", "any successful read in the same app",
                  "oldest tool results", "Nobody answers", f"{act.RECALL_BUDGET:,}",
                  f"{act.MAX_CALLS} calls", f"{act.MAX_INPUT_TOKENS:,}",
                  f"{act.MAX_TOTAL_TOKENS:,}", f"{act.ACT_TIMEOUT_SECONDS} seconds")
        self.assertNotIn("matching read", TEXT)

    def test_tools_name_both_assistants_and_models(self):
        self.says("claude-sonnet-5-5", "Codex with GPT Luna (high")

    def test_runtime_model_is_named(self):
        self.says(act.ALLOWED_MODEL)


if __name__ == "__main__":
    unittest.main()
