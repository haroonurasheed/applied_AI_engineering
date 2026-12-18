# 05 — Model Context Protocol (MCP)

**Status:** complete · 93 offline tests · 99% coverage of `src/` · `ruff` and `mypy --strict` clean ·
**not yet verified against the live OpenAI/Anthropic APIs, and the Streamable HTTP transport is untested**
(see [Limitations](#limitations-and-open-items))

An MCP **server** that exposes Module 03's tool registry (plus a resource and a prompt), a synchronous MCP
**client** connection, and a bridge that turns a server's tools into Module 03 tools so a Module 04 **agent**
can use them with an allow-list and local validation. Written against the official `mcp` Python SDK **2.x**
(tested with 2.3). The offline demo talks to a real server over a real stdio subprocess: no keys, no network.

## Layout

```
05_mcp/
├── README.md
├── src/
│   ├── __init__.py          # registers module 04 as `agents` (→ 03 `function_calling` → 02 `llm_apis`)
│   ├── server.py            # create_server(registry, …), serve_stdio, StaticResource, PromptTemplate
│   ├── client.py            # McpConnection (sync facade over the async SDK client) + error types
│   ├── remote_tools.py      # remote_tools(connection, allow=…): MCP tools → module 03 Tools
│   └── examples/
│       ├── support_server.py   # stdio server: 3 tools + policy resource + prompt
│       └── agent_with_mcp.py   # agent using the server over stdio (offline script, or live)
└── tests/                   # test_server, test_client, test_remote_tools, test_agent_integration,
                             # test_stdio_integration, test_examples (+ helpers.py, stdio_env_server.py)
```

## Setup and commands

```bash
# from the repository root, with the venv active
pip install -r requirements-dev.txt       # adds mcp>=2.0 (plus jsonschema, anyio, already transitive)

cd 05_mcp
python -m src.examples.agent_with_mcp     # offline; launches the stdio server as a subprocess (~10 s: imports)
# live and billed; needs keys AND model names in .env (exits with status 2 and a message otherwise)
python -m src.examples.agent_with_mcp --provider anthropic "Where is ORD-20001? I am CUST-1001."
```

Checks (from the repository root):

```bash
pytest 05_mcp --cov=05_mcp/src --cov-report=term-missing
ruff check . && ruff format --check .
scripts/typecheck.sh        # mypy --strict per module; shims modules 02-04 for the modules that import them
```

## Reuse of earlier modules

* **Module 03:** the `ToolRegistry`/`Tool` types, the `ToolExecutor` (the server runs every MCP tool call
  through it), the three example tools, and the provider adapters.
* **Module 04:** `Agent`/`AgentSpec`/`Orchestrator`, the scripted fake LLM, and `build_live_adapter`.
* **Module 02:** error taxonomy and the example helpers (via 03's alias chain).
* No earlier module was changed for this one. Tests alias this module as `mcp_support`, **not** `mcp`
  (that name is the SDK).

## 1. What MCP is

The **Model Context Protocol** is an open standard (JSON-RPC 2.0) that lets an AI *application* discover and use
capabilities from separate *servers*. The application embeds an MCP **client** (one per server); each server
offers up to three kinds of things:

| Primitive | What | Controlled by | Here |
|---|---|---|---|
| **Tools** | Actions the model may request | the model | Module 03's three tools |
| **Resources** | Read-only data addressed by URI | the application | `policy://returns` |
| **Prompts** | Parameterised prompt templates | the user | `order_inquiry(order_id, customer_id)` |

**Lifecycle:** the client connects, the two sides negotiate protocol version and capabilities
(`initialize`), then the client calls `tools/list`, `tools/call`, `resources/read`, `prompts/get`, and so on.
**Transports:** *stdio* (the client launches the server as a subprocess and speaks over stdin/stdout: local,
simplest) and *Streamable HTTP* (a URL: remote, needs authentication). Never `print` in a stdio server: stdout
carries the protocol (log to stderr).

## 2. Function calling vs MCP

MCP does not replace function calling; it sits beside it:

```
MCP server ──(tools/list)──► MCP client in your app ──► your Tool objects ──► provider function-calling request
MCP server ◄─(tools/call)─── MCP client in your app ◄── tool request from the model (via the agent loop)
```

Function calling is how a *model* asks for a tool; MCP is how an *application* discovers and invokes tools that
live in someone else's process. `remote_tools()` is exactly that join: it wraps MCP tools as Module 03 `Tool`s,
so the agent loop, executor and both provider adapters work unchanged.

## 3. The server ([`server.py`](src/server.py))

`create_server(registry, name=…, resources=…, prompts=…)` serves a Module 03 registry.

* **Tools** use each tool's own JSON Schema and run through `ToolExecutor`, so MCP callers get the same
  validation, timeouts, result-size limits and safe error messages as in-process callers. Failures come back as
  `CallToolResult(is_error=True)` with `"<error_type>: <message>"` (field names, never the rejected values).
* **Why the low-level `Server` and not the `MCPServer` decorator API?** `@mcp.tool()` derives the schema from a
  function signature, and (as tested) echoes raw validation text including the caller's values. We already have
  schemas and a hardened executor, so explicit handlers are the better fit. For a greenfield server,
  `MCPServer` is the ergonomic official choice.
* **Resources** are an explicit allow-list of fixed documents by exact URI: no file paths, no templates, so no
  path traversal. **Prompts** substitute arguments as plain text (length-limited, never evaluated).

## 4. The client ([`client.py`](src/client.py))

`McpConnection(target)` accepts an in-process `Server` (tests), `StdioServerParameters` (subprocess) or an
`http(s)://` URL. The SDK client is `async` but Module 03/04 call tools synchronously from worker threads, so the
connection owns a dedicated event-loop thread for the session and exposes blocking methods
(`list_tools`, `call_tool`, `read_resource`, `list_prompts`, `get_prompt`) that use `run_coroutine_threadsafe` with
timeouts; a timed-out request is cancelled. Errors map to `McpConnectionError`, `McpTimeoutError`,
`McpProtocolError` (a crashed server surfaces as a connection error, not a hang).

## 5. Agents using MCP tools ([`remote_tools.py`](src/remote_tools.py))

```python
with McpConnection(server_parameters()) as conn:
    tools = remote_tools(conn, allow=["order_status", "customer_lookup"], prefix="mcp_")
    agent = Agent(AgentSpec("support", "…", "…", tools=tools), adapter)  # module 04
    agent.run("Where is ORD-20001? I am CUST-1001.")
```

The server also offers `invoice_calculator`; because it is not on the allow-list the agent cannot call it, even if
the model asks (the demo shows `unknown_tool`).

## 6. Security considerations (the client is the trust boundary)

* **The server is not trusted.** Tool descriptions, instructions, schemas, results and resource text are untrusted
  data: possible **prompt injection** or **tool poisoning** (a malicious description that steers the model).
  Descriptions are stripped of control characters and capped at 1024 chars; schemas are size-limited and checked;
  results and resources are capped; non-text content becomes a placeholder.
* **Allow-list, least privilege.** `allow` is required. A server that later adds a dangerous tool, or a look-alike
  of a trusted one (`prefix` also namespaces), gains nothing.
* **Local validation before the call**, against the server's JSON Schema, with no echo of the model's values;
  `$ref`s are resolved only inside the schema (no network fetching).
* **Annotations are hints.** `readOnlyHint` etc. come from the server, so they are never used to grant trust.
* **No reverse capabilities.** Sampling, elicitation and roots callbacks are not registered, so a server cannot make
  this client call a model, ask the user questions or read local directories.
* **stdio subprocess environment.** The SDK launches servers with a minimal environment (PATH etc.), not yours;
  API keys are not inherited unless you pass `env` (tested). A stdio server runs with *your* OS permissions: only
  launch servers you trust.
* **Authentication is out of scope.** stdio relies on the parent process; a remote HTTP server needs real auth
  (OAuth/tokens), TLS and origin/host checks, and the "confused deputy" problem (a server acting with its own
  credentials on behalf of any caller) must be designed against. URL targets are restricted to `http(s)`;
  always use `https` beyond localhost.
* **Destructive tools** would need explicit human confirmation outside the model; none exist here.
* Logs never contain arguments, results or secrets.

## 7. Production error handling

| Failure | Handling |
|---|---|
| Server cannot start / is unreachable | `McpConnectionError` at `open()` (bounded by `connect_timeout_seconds`) |
| Server crashes mid-session | `McpConnectionError`; the agent sees "remote tool server is unavailable" |
| Slow/hung remote tool | `McpTimeoutError`, request cancelled; agent sees "timed out" |
| Remote tool reports an error | Tool failure with the (truncated) message |
| Bad arguments from the model | Rejected locally (`invalid_arguments`), no network call |
| Hostile/unresolvable schema | Rejected at conversion, or "could not be checked" at call time |
| Huge results / resources | Capped, `[truncated]` marker |
| Unknown tool/resource/prompt | Error result / `McpProtocolError` |

## 8. Interview Q&A

**What problem does MCP solve?** The N×M integration problem: every app wiring every tool by hand. With MCP a tool
is written once as a server and any MCP-capable application can use it.

**MCP vs function calling?** Different layers: function calling is the model API feature for requesting tools;
MCP standardises discovery and invocation of tools hosted elsewhere. An MCP client still hands tools to the model
through function calling.

**Tools vs resources vs prompts?** Model-controlled actions, application-controlled read-only context, and
user-controlled templates.

**stdio vs Streamable HTTP?** stdio is a local subprocess with no network and no auth (the parent is the trust
boundary). HTTP is for remote, multi-client servers and needs authentication, TLS and origin checks.

**What are the main security risks of consuming MCP servers?** Prompt injection and tool poisoning through
descriptions and results, over-broad tool sets, a malicious server's reverse requests (sampling/elicitation),
leaking environment secrets to a subprocess, and confused-deputy credentials on remote servers. Mitigations:
allow-list, caps, local validation, no reverse callbacks, minimal subprocess env, real auth for HTTP.

**Why reuse Module 03's executor inside the server?** So safety does not depend on which door a call enters through.

**Why a background thread in the client?** The SDK session must live in one task for its whole life, while the agent
calls from many threads; one loop thread plus `run_coroutine_threadsafe` keeps agent code synchronous.

## Limitations and open items

* **Not verified live:** the agent was exercised with a scripted model, and with the real OpenAI SDK over mocked
  HTTP. Run the demo with `--provider` and your keys to confirm end to end.
* **Streamable HTTP is not exercised** (no sockets in tests; no HTTP server implemented here). The client accepts
  `http(s)` URLs through the SDK, but that path is untested and unauthenticated; only stdio is verified.
* **MCP SDK 2.x API verified against the installed package** (its README, source and runtime behaviour); the
  official site (py.sdk.modelcontextprotocol.io) could not be fetched in this environment.
* No OAuth/authorisation, sampling, elicitation, roots, subscriptions, progress, cancellation from the model's side,
  or resource templates. Server-sent `list_changed` updates are not applied to a running agent's tool set.
* Tool listing is fetched once at conversion; a server whose tools change mid-session needs re-conversion.
* The stdio demo takes ~10 s because the subprocess imports the provider SDKs through Module 03's example tools.
* Tool timeouts cannot kill a hung worker thread on the server side (Module 03 limitation).
