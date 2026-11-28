# Tech debt

Known gaps in the memory service, as of 28 Nov 2026. `/act` is being built separately.

## Real-model results so far (persona A, questions only, LLM judge, one run each)

| Code | Score | Correct | Wrong | Hallucinated |
|---|---|---|---|---|
| Pass 5 before the real-model fixes | 75.2 | 16 | 3 | 1 |
| `44a2c91` | 80.8 | 17 | 2 | 1 |

In the `44a2c91` run, forgetting the job offer also deleted unrelated facts, which caused
both wrong answers. The fixes for that, and the other decisions made after the run
(item slots, the number check, reporter trust, the forget flag), are **only covered by
unit tests**. Rerun the practice persona before relying on them.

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

- **Reporter trust is narrow.** Only whoever first set the current value may change it. If
  the user recorded it before the real owner did, the owner's change stays unconfirmed.
  If a "forget what X said" removes the first statement, the next repeater counts as first.
- **To evaluate in the next traces: first-stater trust.** Does the harness favour letting
  the first stater change a value without a rights transfer, or keeping it unconfirmed?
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
- **`/act` needs the later-wins rule too** for the same duplicate lines.
- **One thing, several names.** "reconciliation migration" and a longer name for it become
  separate entities, so changes and conflicts between them are not linked.
- **Cancellations from chat** can be filed under a person or a new entity instead of the
  event, which then stays unmarked.

## Recall and answers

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

## Unused or unverified

- `derived_views` tables exist in the schema but nothing builds them.
- `docker compose up --build` has not been run on this code; tests ran in
  `python:3.12-slim` with no network.
- `MEMORY.md` is not written and `prompt_history/` is not exported; both are required to
  submit.
