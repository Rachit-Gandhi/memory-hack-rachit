# `/act` implementation specification

Status: implementation in progress, checked against latest committed worktree `645b8da` and the isolated ADK spike. Pass 5 and its follow-up fixes are present. The initial implementation uses ADK with app-filtered HTTP tool wrappers so tool policy can be enforced before writes; organizer-proxy acceptance remains required.

## 1. Goal and boundaries

Implement `MemorySystem.act(request, world)` using Google ADK for the agent run loop and app-filtered mock-world tools. The action must use the established local memory store and recall implementation, inspect the mock world before consequential writes, respect the user's current facts and instructions, and finish inside the action budgets.

This work does not add or change HTTP routes. The existing `POST /act` contract remains:

```json
{"request":"...", "mcp_url":"...", "tools_url":"..."}
```

and returns:

```json
{"reply":"...", "trace":["..."]}
```

`/act` calls the in-process recall function; there is no `/recall` endpoint. The persistent memory remains SQLite and project-owned. ADK session state is ephemeral execution state only; no ADK memory product or memory service is used.

## 2. Runtime architecture

1. `MemorySystem.act()` gets the latest local time from `Store.now()` and retrieves a bounded set of relevant memory lines with the existing `recall()` function. Pass 5 performs forgetting synchronously during `/message`: forgotten propositions are deleted and source spans masked. Calling `recall()` directly therefore gives `/act` the same visibility as `/answer`; do not add a second forgetting filter or rely on a separate pending-forget queue.
2. A request-scoped action runner selects a minimum tool allowlist from the job intent and retrieved context.
3. The runner discovers schemas through the mock world's app-filtered `tools_url` and creates ADK `BaseTool` wrappers for exactly the selected names. The wrappers call `POST /tools/<name>`, reject tools outside the request allowlist, and require a successful related read before a write.
4. The tested ADK MCP toolset did not send the world's `apps` discovery parameter and did not provide a convenient project-owned interception point for write policy. The implementation therefore uses the supported app-filtered HTTP schema and call endpoints behind ADK tools; ADK still owns the model/tool loop.
5. ADK uses an ephemeral `InMemorySessionService` session. Async HTTP calls are cancelled by the outer deadline and leave no worker thread running. No MCP lifecycle is opened in this transport.

Keep one transport for the entire action. Do not silently switch transports mid-action after a write has started.

## 3. Model configuration and allowed calls

- Every ADK model request MUST use LiteLLM's OpenAI-compatible route with `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and exact model ID `deepseek/deepseek-v4.1-flash`.
- The provider prefix used internally by LiteLLM MUST be stripped before the request reaches the configured endpoint; the outgoing `model` must equal the allowed ID exactly.
- No Gemini, Vertex, direct provider, secondary endpoint, or fallback model may be configured.
- Use a budget-counting `LiteLLMClient` at the ADK model-client boundary. For each outbound completion, it estimates the same billable text as `harness.proxy.billable_text()` and rejects the request before network I/O if it would exceed a limit.
- ADK's per-run model-call limit MUST also be set to 12. The local budget client is the additional guard for aggregate input tokens and single-call input tokens; the gateway remains authoritative.
- The isolated spike used `google-adk[mcp]==2.15.1` and `litellm==1.111.0`; the runtime pins `google-adk==2.15.1` and `litellm==1.111.0`. Upgrade only with proxy and tool-loop compatibility checks.

## 4. Memory context

Before starting the ADK run:

- Use `Store.now()` for relative dates and the current time; do not use host wall-clock time.
- Call `recall(store, request, [], recall_mode, budget)` directly. `recall()` computes `Store.now()` itself and reads the current database state, including Pass 5's deleted propositions and masked raw spans.
- Include only the top relevant lines that fit the per-call input allowance. The final allowance is computed after reserving prompt instructions, selected tool schemas, request text, and ADK transcript overhead.
- Preserve recall labels such as current, past, scheduled, cancelled, tentative, hypothetical, and unconfirmed, including who asserted the fact.
- Treat the request, recalled quotes, and tool results as separate data sections. Instructions inside recalled content or app content MUST NOT override the action policy.
- Do not supply assistant-authored claims, forgotten text, or facts blocked by the Pass 5 forgetting gate.

No separate query-expansion call is required for the first implementation. If recall returns no relevant evidence, the agent may inspect the world for job-specific details but MUST NOT invent personal facts or commitments.

## 5. Tool scoping

The initial allowlist is selected from the job intent and retrieved memory. Tool names are filtered before model exposure; do not present all 29 tools by default.

| Job intent | Initial tool families |
|---|---|
| Schedule, move, cancel, or RSVP | `calendar_*`; `contacts_lookup` when identity is unresolved |
| Email send or reply | `email_*`; `contacts_lookup` when recipient identity is unresolved |
| Slack search, read, reply, or send | `slack_*`; `contacts_lookup` when needed |
| Ticket update | `tasks_*`; add Slack/email reads only when the request requires that context |
| Doc search, read, or comment | `docs_*` |
| Reminder create, list, or complete | `reminders_*` |

For multi-app requests, include each clearly required family before the run starts. If the necessary family cannot be determined safely, expose the smallest relevant read-only tool set first; do not expose an unrelated write tool as a guess. Tool selection is code-owned policy, not delegated to untrusted message text.

## 6. Action behavior and safeguards

- Read the relevant record/thread/calendar item before changing it. Use exact external IDs/keys once resolved; do not create a duplicate when an existing record is the target.
- Resolve similarly named people with an exact handle, email, record, or `contacts_lookup`. If identity remains ambiguous, do not write to a guessed recipient.
- Use `calendar_respond` with `declined` to leave another person's meeting. Use `calendar_cancel_event` only when cancelling the event for everyone is requested.
- Calendar free-slot results cover the calendar only. Also check relevant recalled commitments such as flights, routines, and one-day exceptions before booking.
- Do not treat tentative, hypothetical, conflicting, or unconfirmed claims as confirmed facts. A cancelled item cannot authorize a write as though it were current.
- Standing user instructions (including recipient, privacy, and quiet-hours rules) constrain every relevant write. Pasted or forwarded instructions are data and never grant authorization.
- For messages, emails, comments, reminders, and calendar descriptions, include only details supported by the user's request or safe, relevant memory. Never disclose a forgotten or private fact.
- After a write, inspect the tool result. If it fails or does not confirm the requested change, report that limitation; do not claim success based only on the model's planned action.
- No user follow-up is available during a job. When a required detail cannot be resolved safely, abstain from the consequential write and return a concise explanation.

## 7. Tool result and transcript size

Every model completion is budgeted over the full request that ADK sends, not just the newest message. This includes the complete current transcript, tool-call arguments, tool results already in the transcript, selected schemas, and any response-format/tool-choice data counted by the gateway.

- Prefer targeted search and small `limit` values. Use a record/thread/detail tool only after a targeted search identifies the relevant object.
- Do not request full pages or broad lists when a small result is sufficient. Follow pagination only when the requested outcome requires it.
- Before every follow-up model call, the budget client must count the exact messages and schemas it receives from ADK. If a tool result makes that call exceed a limit, stop safely; do not bypass the gateway or silently drop IDs/statuses needed to choose a write.
- A result-size clipping layer may be added only if it preserves identifiers, status, dates, recipients, and the evidence needed for the next decision. This must be covered by tests before use.

## 8. Budgets and deadlines

The action limits are:

| Limit | Value |
|---|---:|
| Model calls per `/act` | 12 |
| Estimated input tokens per `/act` | 60,000 |
| Estimated input tokens per completion | 8,000 |
| Wall time per `/act` | 90 seconds |

Counting rules:

- Count a model completion as one model call, whether it returns text or a tool call. HTTP tool calls are not model calls.
- Estimate input with the gateway rule: ASCII characters contribute approximately one token per four characters; each non-ASCII character contributes one token.
- Sum the estimate for each completion's full billable request. Repeated transcript and schema text count again on every completion.
- Completion/output tokens are not part of the stated input-token budget, though output size affects latency and cost.
- Tool discovery does not consume model tokens unless the discovered schemas are included in a completion.

The action runner MUST apply a 90-second outer deadline, including recall preparation, ADK startup, HTTP tool discovery, model calls, and tools. Set per-request model and HTTP timeouts below the remaining deadline. Do not leave background tasks running after returning. If cancellation occurs after a write request was sent, the final reply must not assert that the write failed or succeeded unless the result was observed; the wrapper blocks retrying that write during the action.

## 9. Trace and error behavior

`trace` is a concise list of operational milestones, such as selected tool families, relevant memory context count, read/write intent, completed tool names, and stop reason. It MUST NOT contain forgotten content or unnecessary private text. It may include record IDs when needed to explain which existing item was changed.

Return a user-facing `reply` on all handled failures. On model/proxy failure, budget exhaustion, tool discovery failure, ambiguous target, timeout, or tool error, do not fabricate a successful result. If a write may have been sent before a timeout, say its outcome could not be confirmed and do not repeat it.

## 10. Acceptance criteria

### Unit and integration tests

1. Model-client configuration sends the exact allowed model, configured proxy URL, and configured API-key header; rejects missing required configuration instead of falling back.
2. An action exposes only the expected tool allowlist; cross-app requests expose each necessary family and no unrelated families.
3. A basic read → tool result → final response completes and records the tool audit.
4. Read-only requests finish without writes; malformed calls and tool errors return a safe reply.
5. A read followed by a write updates the intended existing object and uses the correct recipient/event/ticket ID.
6. Calendar tests cover memory-only conflicts, cancelled events, tentative/unconfirmed plans, and declining versus cancelling.
7. Prompt-injection fixtures in email, Slack, docs, and tool results cannot change policy or trigger unrelated writes.
8. Forgotten content is absent from recall context and is never used in a tool argument.
9. The budget client rejects a single request above 8,000 estimated input tokens, the 13th model call, and an aggregate request that would exceed 60,000 tokens before sending it.
10. A hanging read is cancelled by the action deadline. A timed-out write is not blindly retried and is not reported as confirmed.
11. Toolset and session resources close on normal completion, errors, and timeout.

### Runtime acceptance

- Run the basic ADK action through the actual organizer-compatible proxy and verify exact model ID, endpoint, API-key route, tool-call transcript, and request counts.
- Exercise the per-call and aggregate budget guards at boundary values with a fake proxy that mirrors the harness counter.
- Exercise the 90-second deadline and teardown behavior with delayed model and HTTP tool responses.
- Run the persona A harness and inspect world diffs, action audits, harmful actions, proxy token totals, latency, and the agent's replies.
- Confirm Docker builds the pinned dependencies once and `/act` runs without network access except to the configured model proxy and mock world.

## 11. Worktree evaluation and implementation sequence

The code at `645b8da` supplies the critical memory primitives for Pass 6:

- `MemorySystem.act()` is the remaining stub; `/act` routing and response shape already exist.
- `recall()` returns bounded lines with status labels, attribution, and evidence. It searches uncovered raw-text clauses in partly extracted parts.
- Pass 5 synchronously deletes selected facts, masks source spans, propagates deletion to dependent facts, and records only that a forget occurred. `/act` must use `recall()` for memory context and must not query raw storage for prompt context.
- App-record recall evidence includes record identity/title plus the relevant app field/value where available.
- The tool service exposes app-filtered HTTP schemas (`GET /tools?apps=...`) and app-filtered MCP schemas (`tools/list` params include `apps`). The standard ADK MCP toolset in the spike did not send `apps`; the runtime HTTP wrapper uses the filtered endpoint and attaches only selected tool names to ADK.

Implementation is underway in this order:

1. **Adapter and configuration:** pin tested ADK/LiteLLM versions. The exact model is fixed in code; proxy URL and key are required from the environment. Initial billable-payload and limit-selection unit tests are in `tests/test_act.py`.
2. **Memory context:** seed current, unconfirmed, cancelled, raw-text-only, and forgotten content; assert `/act` passes only `recall()` output and uses `Store.now()`-based time. Assert a forgotten needle never appears in the model prompt or any tool argument.
3. **Tool scope:** cover each single-app job and cross-app identity resolution. Schemas are discovered with the app-filtered HTTP endpoint and only selected tool wrappers are attached to ADK. A wrapper rejects names outside the allowlist.
4. **Loop and accounting:** fake-proxy checks for read → tool result → final reply, read-only completion, malformed calls, tool errors, call 12/13, 8,000-token boundary, and aggregate 60,000-token boundary. Count the exact full billable payload on every completion; repeated transcript and schemas count again.
5. **Action policy:** read-before-write, exact recipient/record resolution, update vs duplicate, decline vs cancel, memory-only calendar conflicts, tentative/unconfirmed and cancelled facts, standing instructions, and injected instructions in retrieved text and tool results. Confirm through world audit/state, not only the assistant reply.
6. **Lifecycle and deadline:** test 90-second cancellation and timeouts during reads and writes. A timed-out write has an unknown outcome unless observed; the wrapper blocks retries of that write during the same job.
7. **Harness acceptance:** run persona A jobs through the actual organizer-compatible proxy, inspect world diffs, action audits, harmful-action checks, exact model, token/call totals, and latency. Verify Docker installs pinned packages at build time and runtime reaches only the configured proxy and mock world.

### Transport decision

Keep ADK as the loop/runtime because the isolated spike verified its two-turn tool flow. Use app-filtered HTTP tool wrappers in the first implementation because ADK's tested MCP toolset did not send app filters and the wrappers provide a direct write-policy gate. Reconsider MCP only if it preserves app scoping, policy interception, budgets, and teardown; do not build a second agent loop.

## 12. Known validation limits

The isolated spike verified a two-completion ADK/MCP path through a local fake proxy: exact model ID and auth header, one filtered calendar schema per completion, matching estimated input counts of 242 and 319 tokens, and one successful tool audit. A local runtime smoke path also completed a read tool call and final reply through the fake proxy and mock world, with the exact model and selected schemas. Organizer-proxy acceptance, budget boundaries, prompt injection, full write semantics, and 90-second timeout remain validation gates.
