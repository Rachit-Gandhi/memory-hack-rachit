# ADK / MCP scratch evaluation

This is an isolated spike under `scratch_adk/`; it is not integrated into the service and is not committed. The scratch environment installed `google-adk[mcp]==2.15.1` and `litellm==1.111.0` in a venv under this worktree only.

## What the spike does

`scratch_adk/spike.py` constructs an ADK `LlmAgent` using `LiteLlm` configured from `OPENAI_BASE_URL` and `OPENAI_API_KEY`, attaches an ADK `McpToolset` for the world’s Streamable HTTP endpoint, and runs one ephemeral `InMemorySessionService` session through `Runner.run_async()`. Its tool filter exposes only `calendar_list_events`. A local fake OpenAI-compatible proxy returns one tool call followed by a final answer; no external provider is contacted.

The fake proxy rejects a wrong path, API-key header, model name, or tool-schema set. The MCP connection points to the in-process hackathon mock world. The reportable run output (model, auth/path, schema list, call/token counts, and world audit) is recorded below after the one local validation.

## Budget findings

- **Model-call cap:** ADK Python 2.15.1 exposes `RunConfig(max_llm_calls=...)`; the spike sets it to 12. In the installed source, the per-run invocation context increments and enforces this before an outbound model call. This can own the call-count limit.
- **Input-token cap:** ADK’s runner has no matching aggregate input-token budget setting. The spike wraps `LiteLLMClient.acompletion()` to estimate the same billable text as `harness.proxy` before each outbound call, rejecting inputs above 8,000 tokens or a cumulative total above 60,000. The fake proxy also estimates each accepted request using the harness counting rule. This guard is custom code, though it sits at ADK’s model-client boundary. The organizer proxy remains authoritative during evaluation.
- **What counts:** The limits are per `/act` model calls, not tool calls. Input tokens are summed across every model request in that job. Each request counts the full current transcript again, including the system instruction, user request, tool arguments/results, schemas, and prior assistant tool calls. Thus repeated schemas and tool results count again on later turns. Each individual completion also has the 8,000-token ceiling.
- **Time cap:** ADK has no `/act` 90-second invocation deadline in this scratch. `asyncio.wait_for()` around the async runner is straightforward, but this still needs a production timeout test. MCP HTTP calls also need bounded connection/read timeouts. A timeout after a write begins needs care because cancellation does not prove the remote side effect did not happen.

## Tool discovery and lifecycle

ADK’s MCP toolset calls MCP `tools/list`, converts the results to ADK tools, then applies `tool_filter` before exposing tools to the model. A per-action predicate can scope the model-visible schemas. The current mock MCP endpoint can list all 29 tools; its custom `apps` filter is not passed through the standard ADK `list_tools()` call, so discovery itself is broad even though the model sees only the selected tool schema. The plain HTTP endpoint’s `?apps=...` is more direct if app-level discovery must be narrow at the server.

The runner lifecycle is manageable: create an in-memory session for one action, call `run_async()`, and close the toolset in `finally`. No ADK memory service is used. The persistent memory remains the project’s SQLite store and local recall code.

## Validation record

The local fake-proxy/mock-world run completed:

- Final reply: `There are no events in that window.`
- Model requests: 2. Both used exactly `deepseek/deepseek-v4.1-flash`.
- Endpoint: `/v1/chat/completions`; the fake proxy verified `Authorization: Bearer local-spike-key`.
- Tool schemas: exactly one per model call, `calendar_list_events`.
- Input estimates: 242 and 319 tokens; the local adapter guard and fake proxy estimates matched. Total: 561 estimated input tokens.
- World audit: one successful `calendar_list_events` call.

The first run reached completion of `run_agent()` but raised while assembling the report because the scratch script referenced `server.state`; the report collection was corrected to use `world.server.get_world("default").audit_since()`. The successful rerun used `PYTHONPATH=.` and verified the path and auth header as well as the exact model and schema subset.

No real model provider was called. This validates ADK against a local fake OpenAI-compatible proxy, not the organizer’s actual proxy; it does not prove the organizer gateway accepts LiteLLM’s complete request envelope or tool transcript. The run was a short normal-path smoke check, not a 90-second timeout/cancellation stress test or a 12-call / 60k-token boundary test. No files in the main checkout were changed.

## Current assessment

ADK removes the need to write the conversation/tool-call loop and MCP transport/session code; the basic proxy and MCP flow worked in the scratch run. It does not remove the need to write the job-specific memory context, tool scoping, action safeguards, deadline handling, and precise input-token accounting. The dependencies and configuration are therefore more substantial than the custom HTTP loop, while the custom budget wrapper remains necessary either way. Before adoption, run the same minimal scenario against the actual evaluation proxy and validate the call/token guards and the 90-second cancellation path.
