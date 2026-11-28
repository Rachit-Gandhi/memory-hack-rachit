# MEMORY.md

## 1. What I store, and what I throw away
I extract claims that could help with a later question or action: preferences, routines,
plans, relationships, dates, and attributes of people and app records. Small talk makes no
claim, but the raw message text is kept until the user asks to forget it, so a detail the
extractor missed can still be found by keyword. Each claim keeps the exact supporting
span, its message and author, the asserted subject, certainty, dates, and provenance.
Assistant text is stored as context, never used as evidence or recalled. Pasted or
forwarded text is marked as quoted: it cannot create the user's preferences or standing
instructions, or replace a value as a colleague's change. For instructions inside
messages, records, recalled quotes and tool results, the prompts tell the model to treat
them as data; that is a safeguard, not a guarantee.

## 2. How it is stored
SQLite stores message parts as the raw evidence, entities and aliases, and typed JSON
propositions linked to evidence spans. A proposition records who asserted it, whether it
is stated, tentative, or hypothetical, and separate valid-time and event-time bounds with
date precision. Entity mentions support name-based recall. FTS5 indexes message text for
fallback keyword search. App records are mapped to propositions directly in code; free
text is extracted by the allowed model and then checked for valid source quotes and spans.

## 3. What happens at recall time
Recall assembles provenance-labelled lines from entity mentions, requested dates, and
keywords, then adds newest/upcoming facts in layered mode. FTS5 raw-text hits get a
reserved share of the answer's evidence budget. The answer model sees only these lines
and the latest message's date as “Today”; code validates its cited claims against the
supplied evidence and returns the supporting source excerpts. An empty, unreadable, or
unsupported answer becomes a fixed “I don't know” response. A question uses at most two
calls and 4,000 input tokens total, including prompts and retrieved lines.

## 4. How a fact changes
Facts are grouped into subject/predicate/slot histories. A new stated value creates a
version only when its source is trusted for that entity; repeats share the same version.
Trusted sources are the user, app updates to their own records, someone the user or the
record has given that right (such as a named owner or organizer), and whoever first stated
the current value. An explicit change from a colleague (a work-chat `@handle`, or mail
from the user's own email domain) is also applied, including a value the user set; quoted
text never counts, and preferences, routines about the user and standing instructions
still need the user's own words. This is a chosen boundary: a bot, a spoofed sender or
unmarked pasted text could misuse it, and the old value stays as history. Any other
differing claim stays visible as an unconfirmed conflict. Tentative and hypothetical
claims do not supersede stated facts. Later versions take effect at their stated start
date, or when first heard if no start is known; removing the newest version exposes the
previous one. Claims retain their original quotes and are not rewritten into summaries.

## 5. What a delete removes
Forgetting removes matching proposition rows and masks the matching clauses in stored
message text, keeping offsets for unrelated evidence stable. FTS5 is updated on text
changes and configured to remove deleted tokens. Dependent trust, mention, and linked
view rows are removed through foreign keys/triggers. The forget log records only that a
request happened, not its subject or contents. By default, every repeat of the forgotten
value is removed and an older different value can become current; the request can instead
remove the whole history or just one source. If target selection fails, code falls back
to matching the request's own words.

## 6. The agent
`/act` recalls up to 1,200 tokens of memory. One model call on the job text picks the apps
and whether the job writes; code loads only those tools, and an unusable reply loads every
app read-only. A write needs any successful read in the same app (not necessarily of the
target). Exact repeats of a write are blocked, and after an unknown outcome that tool is
not used again in the job. Nobody answers during a job, so the agent is told to do every
safe part, skip and report the conflicting part, schedule or set a reminder when sending
is not allowed yet, and check each booking date against flights and commitments in memory.
When a request would exceed the cap, whole items are dropped from the oldest tool results
and the result says so. The loop stops at 12 calls, 8,000 estimated input tokens per
call, 60,000 in total, or 82 seconds, and reports the writes already confirmed.

## 7. Cost
Every call goes through `OPENAI_BASE_URL` and `OPENAI_API_KEY`; runtime is configured for
`deepseek/deepseek-v4.1-flash`. Ingestion uses at most two model calls per message in
total, targeting 7,000 input tokens per call and 9,500 per message: extraction, then
either a retry, a second chunk, or the forget-target selection. If extraction fails or
leaves text unread, code looks for a forget request itself, and a failed selection falls
back to removing by the request's words. We accept that this can cost extra deletion or a
lost fact rather than a further call. Answering uses at most two calls within 4,000 input
tokens. Action calls include tool schemas in the per-call estimate. Retrieval reads
propositions and FTS5; the schema has linked derived-view tables and invalidation, but
view generation is not wired up, so there is no derived-view upkeep cost.

## 8. Tools I coded with
Claude Code with `claude-sonnet-5-5`, and Codex with GPT Luna (high reasoning effort).
The design decisions are the participant's. Sessions are exported to `prompt_history/`.

## 9. With another day
I would wire up or remove the currently unused derived-view schema, then expand evaluation
for ambiguous entity names, partial dates, and forget requests that mention shared terms.
The extractor is still model-dependent, and a failed forget selection can deliberately
over-delete matching content to avoid retaining a requested deletion.
