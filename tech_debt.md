# Tech debt

Known gaps in the memory service, as of 28 Nov 2026.

## Real-model results so far (persona A, questions only, LLM judge, one run each)

| Code | Score | Correct | Wrong | Hallucinated |
|---|---|---|---|---|
| Pass 5 before the real-model fixes | 75.2 | 16 | 3 | 1 |
| `44a2c91` | 80.8 | 17 | 2 | 1 |
| `645b8da` | 73.0 | 15 (+1 partial) | 3 | 1 |

On `645b8da`: forgetting passed all made-up probes (5 of 5 wordings, 3 of 3 non-requests,
older value restored 3 of 3) and removed only the job-offer messages on the persona. The
lost points were the weekly summary cut off at 1,000 output tokens, two episode questions
blocked by the claim check, and one answer the model declined.

In the `44a2c91` run, forgetting the job offer also deleted unrelated facts; fixed since.

## Full run: questions and jobs (persona A, LLM judge, one run)

Score **77.0**: questions 74.9 (16 correct, 3 wrong, 1 hallucinated), actions 80.2
(6 correct, 1 partial, 1 wrong, none harmful). No gateway rejections.

- Weekly-summary question: the answer was cut off at 1,000 output tokens.
- Next-episode question: blocked by the claim check. A show-preference question: the
  model said unknown. Trip to-dos question: graded hallucinated.
- Gym job booked Friday evening over the flight, then mentioned the clash. The prompt
  line telling it to check each date did not prevent this.
- Update-for-Rohan job used all its calls reading and sent nothing.

Job-only runs before it scored 70.0 (first merge) and 80.0 (new action rules), weighted.

Rerun of the two items after a 1,500-token answer limit and a calls-remaining line, both
still failing: the weekly summary was complete (1,022 tokens) but the claim check rejected
the answer text; the update-for-Rohan job ran out of the 60,000 total tokens on its 11th
request, having kept reading after being told to stop.

Full run of `1eb16a5` under `docker compose`: **85.5** (questions 94.4, actions 72.2,
none harmful). Two jobs replied that a message was sent after calling no write tool. Since
then a job with no write is reminded once and the reply says nothing changed. The reminder
could push a write where holding back was right.

Final run of `2e5be6f` under `docker compose`: **93.1** (questions 90.6: 17 correct, 2
partial, 1 wrong, none hallucinated; actions 97.0: 8 of 8, none harmful). One run on one
dev persona. The wrong answer ("did anyone at work ask me for something?") was drafted
correctly and then rejected by the claim check.

## Deleting and forgetting (highest risk)

- **Detection is the model's call.** An explicit `forget_request: false` on a real request
  deletes nothing. Code only looks for "forget/delete/erase/scrub" when the model gave no
  answer or part of the message went unread. A code backstop was considered and rejected
  because it deletes on ordinary sentences.
- **Flagged but not quoted** masks everything the user said in that message. If the target
  call also fails, code over-deletes using the words of the whole message.
- **Keyword over-delete is broad.** When the target call fails, any shared word counts:
  forgetting a "job offer" has also masked a "build job" sentence.
- **The target call can miss mentions.** A paraphrase it skips survives unless it holds all
  the request's words or a removed name.
- **Number check limits.** It applies only when something stored holds the named numbers;
  otherwise the pick is trusted. Number words ("two") and month names are not compared.
- **Text only.** A later message that repeats a forgotten fact is stored again.

## Trust and versions

- **Quoted text is not remembered as quoted.** The flag limits what a claim may do when it
  arrives but is not stored: pasted text in the user's chat can fill an empty fact and be
  recalled as said by the user.

- **Reporter trust is narrow.** Only whoever first set the current value may change it. If
  the user recorded it before the real owner did, the owner's change stays unconfirmed.
  If a "forget what X said" removes the first statement, the next repeater counts as first.
- **Colleague changes apply (not yet run on the real model).** An explicit change from an
  `@handle` in Slack, or from the user's email domain, overwrites a value, even the
  user's own. Preferences, routines about the user and standing instructions stay
  protected; quoted text never applies. Check in the next traces.
- **What can poison it:** a bot or outsider with an `@handle`, a spoofed sender address, or
  pasted text the model does not mark as quoted. The model alone decides what is a
  change and what is quoted. The replaced value is kept as history.
- **Public mail domains** are excluded by a short fixed list.
- **A rights transfer is forward-looking.** An earlier unconfirmed change from someone who
  was not the first stater stays unconfirmed after the transfer.
- **Name to handle matching is exact.** Rights given to "Nikhil" cover `@nikhil`, not
  `@nikhil.k` or an email address without a contact record.
- **Item slots accumulate.** Categories, and the user's own deadline, status, schedule and
  owner facts, no longer replace each other unless the model names the fact it changes.
  Old and new values can both read as current. Mitigations to check in the next traces:
  every fact answers `replaces`; the extractor is shown facts sharing words with the
  message first; the answer prompt prefers what was said later.
- **`replaces` across subjects or predicates is ignored.** For example a move filed under an
  event does not replace the same appointment filed under the user. Honouring it was
  deferred because a wrong pick would hide an unrelated fact.
- **One thing, several names.** "reconciliation migration" and a longer name for it become
  separate entities, so changes and conflicts between them are not linked.
- **Cancellations from chat** can be filed under a person or a new entity instead of the
  event, which then stays unmarked.

## Recall and answers

- **A correction can lose its date.** "The flight is at 8 pm" replaced "6 pm on Friday" and
  was dated today.
- **Completions can leave the task open.** A `completed` fact does not replace the `task`
  fact; only the later-wins prompt rule covers it.
- **A failed summary text is replaced by its claims** joined together, which can read
  badly or answer a yes/no question indirectly. One failing claim still rejects it all.
  Not yet run on the real model.
- **Derived answers are often blocked** ("next episode is 6", a total of episodes) when the
  model does not mark the number as computed.

- **Claim checks cover numbers, times, dates and names only.** A wrong word ("coffee" for
  "tea") passes, as does an unknown name that starts a sentence. A message's sent time
  can count as support for a date.
- **A number found only in the question** cannot be corrected: "Is it on the 15th?" may get
  "I don't know".
- **Raw text needs a keyword hit.** `layered` mode fills spare room with facts only, so an
  unextracted detail with no shared word is not found.
- **App evidence** is built from record id, title and value fragments; it has not been
  compared with fuller wording.
- **`RECALL_MODE`** `layered` and `matches` have not been compared.
- **Repeat variation.** The model differs between identical runs; single runs and single
  probes are weak evidence.

## Actions (`/act`)

- **Late in a job only writes are offered** (from the eighth agent call, or under 24,000
  tokens left). A write whose required read never happened is then impossible, and the agent
  may write from trimmed or thin context. Not yet run on the real model.
- **The app choice is one model call** on the job text alone. A missed app cannot be added
  later in the job; a wrong `write: true` leaves only read-before-write and the prompt.
- **Writing jobs get every write tool of the chosen apps,** including cancel-for-everyone.
  Only the prompt separates declining from cancelling.
- **Read-before-write is loose.** Any successful read in the app unlocks the write; it need
  not be the target.
- **Memory context is small and keyword-led** (1,200 tokens, searched with the job text).
  A standing instruction that shares no word with the job may be missing.
- **Large tool results are trimmed** to stay under 8,000 per call: whole items leave the
  oldest results first, so the agent may lose a detail or read it again.
- **Recipient resolution, injected text and quiet hours** rest on the prompt; code does
  not check tool arguments.

## Unused or unverified

- `derived_views` tables exist in the schema but nothing builds them.
- The full run under `docker compose` used the kit's gateway and mock world on this
  machine; the organisers' environment has not been exercised.
- Session exports in `prompt_history/` are scrubbed by pattern matching, not read through.
