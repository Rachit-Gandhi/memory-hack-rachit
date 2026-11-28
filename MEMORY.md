# MEMORY.md

## 1. What I store, and what I throw away
I extract claims that could help with a later question or action: preferences, routines,
plans, relationships, dates, and attributes of people and app records. Small talk makes no
claim, but the raw message text is kept until the user asks to forget it, so a detail the
extractor missed can still be found by keyword. Each claim keeps the exact supporting
span, its message and author, the asserted subject, certainty, dates, and provenance.
Assistant chat replies and free text are context only: no facts are extracted from them
and they are not recalled as raw text. Structured fields of app records the assistant
created or changed are mapped to facts like any other app record. The extractor is asked
to flag pasted or forwarded text. A claim it flags cannot create the user's preferences or
standing instructions, grant trust, request a forget, or count as a colleague's change.
Detection depends on the model; the flag is not stored, so such text can still fill an
empty fact and be recalled under the message sender's name. For instructions inside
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
reserved share of the answer's evidence budget. The answer model sees only these lines and
the latest message's date as “Today”; code checks that each claim cites supplied lines and
that its numbers, dates, times and names appear there (computed numbers need only their
inputs to be present; other wording is not checked), and returns the supporting source
excerpts. If every claim passes but the answer text says something more, the reply is the
checked claims joined together. An empty or unreadable answer, or one with a failing
claim, becomes a fixed “I don't know” response. A question uses at most two calls and
4,000 input tokens total, including prompts and retrieved lines.

## 4. How a fact changes
Facts are grouped into subject/predicate/slot histories. The first stated value in a
history is accepted from any source; replacing it requires a trusted source, and repeats
share the same version. Trusted sources are the user, app updates to their own records,
someone the user or the record has given that right (such as a named owner or organizer),
and whoever first stated the current value. List-like predicates (preferences, plans,
attendees and so on) keep each value separately unless the extractor links it to the one
it replaces. An explicit change from a colleague (a work-chat `@handle`, or mail from the
user's own email domain), as flagged by the extractor, is also applied, including a value
the user set; quoted text never counts, and preferences, routines about the user and
standing instructions still need the user's own words. This is a chosen boundary: a bot, a
spoofed sender or unmarked pasted text could misuse it, and the old value stays as
history. Any other differing claim on the same history stays visible as an unconfirmed
conflict. Tentative and hypothetical claims do not supersede stated facts. Later versions
take effect at their stated start date, or when first heard if no start is known; removing
the newest version exposes the previous one. Claims retain their original quotes and are
not rewritten into summaries.

## 5. What a delete removes
Forgetting removes matching proposition rows and masks the matching clauses in stored
message text, keeping offsets for unrelated evidence stable. FTS5 is updated on text
changes and configured to remove deleted tokens. Dependent trust, mention, and linked view
rows are removed through foreign keys/triggers. The forget log records only that a request
happened, not its subject or contents. By default, repeats of the value in the same fact
history are removed and an older different value can become current; the request can
instead remove the whole history or just one source. Other mentions are removed when the
selection step or word matching finds them, so a differently worded one can survive. If
extraction fails or leaves text unread, code looks for “forget”, “delete”, “erase” or
“scrub” itself, so other phrasings can be missed. If selection fails, picks nothing, or no
call is left for it, code removes what matches the request's words, or the previous user
message if there are none.

## 6. The agent
`/act` recalls up to 1,200 tokens of memory. One model call on the job text picks the apps
and whether the job writes; code loads only those apps' tools plus contacts, with write
tools only if the job writes, and an unusable reply loads every app read-only. If a job
that writes is about to end with no write, the agent is reminded once that nothing was
sent, and may still decline. When no write succeeded, code starts the reply with “No
changes were made”. A write needs a successful call to one of the read tools listed for
it, in the same app (not necessarily of the target). Exact repeats of a write are blocked,
and after an unknown outcome that tool is not used again in the job. Nobody answers during
a job, so the agent is told to do every safe part, skip and report the conflicting part,
schedule or set a reminder when sending is not allowed yet, and check each booking date
against flights and commitments in memory. When a request would exceed the cap, whole
items are dropped from the oldest tool results and the result says so. Each agent call is
told how many calls remain. From the eighth, or when fewer than three full requests of
tokens remain, only write tools are offered, reads are refused and requests are made
smaller so a write and a reply still fit. A write whose required read never happened stays
blocked. The loop stops at 12 calls, 8,000 estimated input tokens per call, 60,000 in
total, or 82 seconds, and reports the writes already confirmed.

## 7. Cost
Every call goes through `OPENAI_BASE_URL` and `OPENAI_API_KEY`; runtime is configured for
`deepseek/deepseek-v4.1-flash`. Ingestion uses at most two model calls per message in
total, targeting 7,000 input tokens per call and 9,500 per message: extraction, then
either a retry, a second chunk, or the forget-target selection. We accept extra deletion,
a missed forget request or a lost fact rather than a further call when a step fails.
Answering uses at most two calls within 4,000 input tokens. Action calls include tool
schemas in the per-call estimate. Retrieval reads propositions and FTS5; the schema has
linked derived-view tables and invalidation, but view generation is not wired up, so there
is no derived-view upkeep cost.

## 8. Tools I coded with
Claude Code with `claude-sonnet-5-5`, and Codex with GPT Luna (high reasoning effort). The
design decisions are the participant's. Sessions are exported to `prompt_history/`.

## 9. With another day
I would wire up or remove the currently unused derived-view schema, then expand evaluation
for ambiguous entity names, partial dates, and forget requests that mention shared terms.
The extractor is still model-dependent, and a failed forget selection can deliberately
over-delete matching content to avoid retaining a requested deletion.
