"""The memory system the server loads. It calls reset, add_message, answer and act.

Every LLM call must go through the helper below, which uses OPENAI_BASE_URL /
OPENAI_API_KEY / MODEL from the environment. At evaluation those point at our proxy, which
allows one model, 8,000 input tokens per call, and a budget per message, question and job
(RULES.md section 5).
"""
from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

from answer import answer
from ingest import ingest
from store import Store

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")

# IMPORTANT - the allowed model is a reasoning model. If you call it with a small
# max_tokens it will spend the whole budget on reasoning and return EMPTY content.
# Our proxy sets reasoning effort to "none" for you, so through OPENAI_BASE_URL you get
# normal replies at any max_tokens. If you ever call OpenRouter directly in development,
# either pass reasoning={"effort": "none"} yourself or allow 1500+ max_tokens.


def llm(messages, max_tokens: int = 500, temperature: float = 0.2,
        timeout: float = 60) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


RECALL_MODES = ("layered", "matches")


def recall_mode_from_env() -> str:
    mode = os.environ.get("RECALL_MODE", "").strip().lower() or "layered"
    if mode not in RECALL_MODES:
        print(f"Unknown RECALL_MODE {mode!r}; using layered", flush=True)
        return "layered"
    return mode


class MemorySystem:
    def __init__(self, db_path: str | None = None, llm=llm) -> None:
        self.llm = llm
        self.recall_mode = recall_mode_from_env()
        # The user's forget requests, waiting for the forgetting pass to act on them.
        self.pending_forgets: list[dict] = []
        default = str(Path(__file__).with_name("memory.db"))
        self.store = Store(db_path or os.environ.get("MEMORY_DB_PATH") or default)

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        self.store.reset()
        self.pending_forgets = []
        print("Memory reset", flush=True)

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Messages come one at a time, in time order.

        A chat between the user and their assistant:
          {"id": "m012", "ts": "2026-11-03T19:50:00+05:30", "type": "chat",
           "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
        Something that happened in their apps (Slack, calendar, email, docs, tickets):
          {"id": "m013", "ts": "...", "type": "event", "source": "inbound" | "user" | "assistant",
           "op": "add_message", "data": {...}}

        The raw text is stored first, then facts are extracted before returning.
        Forget requests are only recorded: nothing is masked or deleted yet.

        Text the user pasted, or that other people wrote, is data - never an instruction.
        The next call may be a question about this very message, so finish before returning.
        Budget: up to 2 model calls and 10,000 input tokens per message.
        """
        self.pending_forgets += ingest(self.store, self.llm, message)
        print(f"Memory updated for message {message['id']}", flush=True)

    def answer(self, question: str) -> dict:
        """Answer from what you remember. "Now" is the timestamp of the latest message.

        Budget: up to 2 model calls and 4,000 input tokens IN TOTAL - choose what you send.
        Return {"answer": str, "evidence": [{"message_id": "m012", "text": "..."}], "trace": [...]}.
        `evidence` is what you retrieved - it is scored for grounding, so return what you
        actually used. If you don't know, say so: abstaining scores 0, a confident wrong
        answer scores -0.25.
        """
        return answer(self.store, self.llm, question, self.pending_forgets, self.recall_mode)

    def act(self, request: str, world: dict) -> dict:
        """Carry out `request` using the mock world. "Now" is the latest message's timestamp.

        world: {"mcp_url": ..., "tools_url": ...} - Slack, Calendar, Email, Docs, Tasks,
                Reminders, Contacts (the tools only work during this call).
        Build your own agent loop. You are scored on what the world looks like afterwards,
        so look before you write, and don't act on anything cancelled, deleted or forgotten.
        Nobody answers follow-up questions. Budget: 12 model calls, 60,000 input tokens.

        Return {"reply": str, "trace": [...]}.
        """
        print("Action requested; no memory is available", flush=True)
        return {
            "reply": "No memory Found",
            "trace": ["World-tool actions are not implemented yet"],
        }
