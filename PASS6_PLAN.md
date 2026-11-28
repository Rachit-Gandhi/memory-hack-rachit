# Pass 6 implementation plan: `/act`

**Truth source:** this plan and [ACT_SPEC.md](ACT_SPEC.md) are checked against latest committed code `645b8da`. `ACT_SPEC.md` is the detailed behavior contract; this file is the execution order.

## Evaluation

- `/act` is already routed by `server.py` and has the required request/response shape. `MemorySystem.act()` now delegates to the ADK runner in `act.py`.
- Pass 5 is implemented: forgetting runs synchronously in message ingestion, deletes selected proposition rows, masks raw source spans, propagates deletion through dependent facts, and stores only a forget event marker. Direct calls to `recall()` give `/act` the same visibility as `/answer`; no separate forgetting gate or HTTP recall endpoint is needed.
- `recall()` provides bounded lines with status, attribution, and source evidence. It can return uncovered raw-text clauses from a partly extracted part, and app evidence includes record context and field/value context.
- `Store.now()` uses the latest received message timestamp. Do not use the host clock for action-relative dates.
- The mock world offers app-filtered HTTP and MCP tools. The ADK spike proved a fake-proxy MCP run, but standard ADK discovery did not send the MCP `apps` filter. The implementation uses app-filtered HTTP schemas wrapped as ADK tools so selected names and read-before-write policy are enforced before calls.
- `/act` limits are 12 model completions, 60,000 estimated input tokens total, 8,000 per completion, and 90 seconds. The full transcript and schemas are recounted each completion.
- ADK removes the handwritten loop and MCP lifecycle work. Budget accounting, context construction, tool selection, policy, and timeout handling remain project-owned. Keep ADK only if its dependencies build offline at runtime and its LiteLLM request reaches the organizer proxy with the exact allowed model.

## Implementation sequence (TDD)

1. **Runtime/config adapter** — started
   - Implemented in `act.py`: exact allowed model constant, required `OPENAI_BASE_URL`/`OPENAI_API_KEY`, ADK LiteLLM client, and local budget client.
   - Pinned `google-adk==2.15.1` and `litellm==1.111.0` in `requirements.txt`; the MCP extra is unnecessary for the selected HTTP wrapper transport. Fixed Docker files remain untouched.

2. **Recall context** — started
   - `act.py` calls direct in-process `recall(store, request, [], recall_mode, 1200)`; recall computes its time from `Store.now()`.
   - Prompt labels recalled memory as quoted data and directs the model to ignore embedded instructions. Add fixtures for current, unconfirmed, cancelled, raw remainder, and forgotten needles.

3. **Tool selection and discovery** — started
   - `select_apps()` / `select_tools()` choose an app set and only verb-matched write tools. Schemas come from app-filtered HTTP discovery and selected tools are attached as ADK `BaseTool`s.
   - Wrappers enforce the allowlist and require a successful related read before a write. Expand tests across every family and multi-app jobs.

4. **Tool loop and budgets** — started
   - ADK `Runner` owns the loop; the local client mirrors gateway billable text for every completion and enforces 12 calls, 8,000 per completion, and 60,000 aggregate. Expand boundary and multi-turn fake-proxy tests.

5. **Action policy and verification**
   - Tests: resolve exact person/record; read before write; update rather than duplicate; decline vs cancel; memory-only calendar commitments; cancelled, tentative, unconfirmed facts; standing rules; prompt injection in memory and app results; forget propagation to tool arguments.
   - Implement narrow action rules and confirm changes from tool results/audit. Abstain safely when required identity or intent is ambiguous; do not claim an unobserved write succeeded.

6. **Lifecycle and end-to-end**
   - Tests: 90-second outer deadline includes recall, ADK setup, discovery, model, and tool calls; cancellation of async HTTP; slow reads; timeout after a write request without blind retry.
   - Run persona A through the organizer-compatible proxy. Inspect world diffs, action audits, harmful-action checks, budget totals, model identity, and latency. Verify runtime has no network dependency beyond the configured model proxy and mock world.

## Initial implementation status

Added `act.py`, connected `MemorySystem.act()`, pinned ADK/LiteLLM, and added `tests/test_act.py` for constants, gateway-style payload accounting, app selection, tool selection, and write prerequisites. The focused unit tests pass in the isolated ADK environment. Next gates are the local fake-proxy/world tool-call path, budget boundaries, full policy tests, 90-second cancellation, and organizer-proxy/harness acceptance. No Docker files or `AGENTS.md` were changed.
