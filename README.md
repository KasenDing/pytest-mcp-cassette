# pytest-mcp-cassette

**VCR-style deterministic record/replay, stream-level fault injection, and protocol contract verification for the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) Python SDK (`mcp 1.x` and `2.x`).**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

## Why `pytest-mcp-cassette`?

Testing MCP clients and servers across `stdio`, `memory`, `streamable_http`, and `asgi` often requires spawning subprocesses, managing live servers, or handling flaky downstream dependencies. `pytest-mcp-cassette` intercepts MCP JSON-RPC `SessionMessage` streams so you can:

- **Record once, replay deterministically offline**: zero subprocess spawning or HTTP traffic during `none` / `once` replay.
- **Scrub secrets and local paths automatically**: built-in redaction for tokens, API keys, headers, and local home paths while keeping `tools/list` JSON Schemas intact.
- **Inject realistic stream faults**: latency with seeded jitter, JSON-RPC errors, tool-level `isError=True` failures, disconnects, timeouts, and malformed frames with Nth-call scheduling (`on_call`, `every_n`, `after_n`, `max_triggers`).
- **Verify MCP contracts**: assert initialization handshakes, method sequences, call counts, `inputSchema` / `outputSchema` conformance, and backward-compatible tool schema diffs.

---

## Installation

```bash
pip install pytest-mcp-cassette
# or with uv:
uv add --dev pytest-mcp-cassette
```

For in-process ASGI testing with Starlette/FastMCP apps:

```bash
pip install "pytest-mcp-cassette[asgi]"
```

Compatible with Python `3.10+`, `mcp 1.x` (`>=1.10,<2` on Python `3.10`), and `mcp 2.x` (`>=1.10,<3` on Python `3.11+`).

---

## Quickstart

```python
import pytest
from mcp.client.session import ClientSession


@pytest.mark.asyncio
@pytest.mark.mcp_cassette(assert_all_played=True)
async def test_calculator_tool(mcp_cassette, mcp_contract):
    async with (
        mcp_cassette.memory(my_mcp_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.list_tools()
        result = await client.call_tool("add", {"a": 2, "b": 3})
        assert result.content[0].text == "5"

    (
        mcp_contract
        .assert_initialized(required_capabilities=["tools"])
        .assert_sequence(["initialize", "notifications/initialized", "tools/list", "tools/call"])
        .assert_all_tools_valid()
        .assert_tool_arguments_valid("add")
        .assert_tool_outputs_valid("add")
        .assert_no_protocol_errors()
        .assert_no_tool_errors()
    )
```

Run once to record into `<test_dir>/cassettes/<test_name>.yaml`, then run offline in CI:

```bash
pytest --mcp-record-mode=none
```

---

## Supported Transports

Every transport exposes a uniform `(read_stream, write_stream)` async context manager compatible with `mcp.client.session.ClientSession`:

- **In-memory**: `mcp_cassette.memory(server, raise_exceptions=False)` (`FastMCP` on `mcp 1.x`, `MCPServer` on `mcp 2.x`, or low-level `Server`)
- **Stdio subprocess**: `mcp_cassette.stdio(StdioServerParameters(...))` — replays offline without spawning a child process
- **Streamable HTTP**: `mcp_cassette.streamable_http(url, ...)` — replays offline without making network calls
- **ASGI in-process**: `mcp_cassette.asgi(app, url="http://testserver/mcp")` — works seamlessly with both `httpx` (`mcp 1.x`) and `httpx2` (`mcp 2.x`)
- **Custom stream pair**: `mcp_cassette.wrap(read_stream, write_stream)`

---

## Record Modes & Matching

| Mode | Behavior |
| :--- | :--- |
| `once` *(default)* | Replay if the cassette file exists; record and save if missing. |
| `none` | Strict offline replay. Missing cassette or unmatched request raises `CassetteMissError`. |
| `new_episodes` | Replay matching interactions; forward unmatched requests live and append them. |
| `all` | Always hit live transport and overwrite the cassette on exit. |

- Default matchers: `("method", "tool_name", "arguments", "uri", "prompt_name")`.
- JSON-RPC `id` values are normalized on save (`"req-0"`, `"req-1"`, ...) and remapped dynamically to live request IDs on replay.
- `sequential=True` (default) replays matching interactions in FIFO order; set `sequential=False` for reusable matching.
- Partial cassettes are **not** persisted when a test fails unless `save_on_error=True`.

---

## Redaction

By default, `Redactor` scrubs sensitive keys (`authorization`, `api_key`, `apikey`, `token`, `access_token`, `refresh_token`, `secret`, `password`, `cookie`, `set-cookie`, `x-api-key`) and local user home paths before writing cassettes, while preserving `tools/list` `inputSchema`/`outputSchema` definitions.

Customize via `Redactor` or `@pytest.mark.mcp_cassette(...)`:

- `redact_keys`: additional or custom key names
- `redact_patterns`: list of regex strings or compiled patterns
- `redact_paths`: dot-paths (supports `*` wildcards, e.g. `"params.arguments.headers.*"`)
- `redact_local_paths`: enable/disable automatic home-path scrubbing (`True` by default)
- `redact_fn`: custom `Callable[[dict], dict]`

---

## Fault Injection

Use the `mcp_fault_injector` fixture (automatically attached to `mcp_cassette`) or pass `interceptors=[FaultInjector(...)]` to `CassetteSession`. Faults work identically across live and offline replay transports:

```python
import pytest
from mcp.client.session import ClientSession
from pytest_mcp_cassette import JsonRpcErrorFault


@pytest.mark.asyncio
@pytest.mark.mcp_cassette(name="retry_flow")
async def test_retry_after_transient_error(mcp_cassette, mcp_fault_injector):
    mcp_fault_injector.add(
        JsonRpcErrorFault(code=-32000, message="rate limit"),
        tool_name="fetch_item",
        on_call=[1, 2],  # calls 1 and 2 fail; call 3 succeeds
    )
    async with (
        mcp_cassette.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        ...
```

Available fault primitives:

- `LatencyFault(delay_ms, jitter_ms=0.0, seed=None)`
- `JsonRpcErrorFault(code=-32603, message="Injected JSON-RPC error", data=None)`
- `ToolErrorFault(message, content=None, structured_content=None)`
- `DisconnectFault(when="before_response"|"after_request"|"mid_stream", exc=None)`
- `TimeoutFault(delay_seconds=None, raise_timeout=False)`
- `MalformedFrameFault(raw_payload="{malformed-json", exc=None, close_after=True)`

Rule targeting supports `method`, `tool_name`, `arguments_subset`, `predicate`, and scheduling via `on_call`, `every_n`, `after_n`, and `max_triggers`.

---

## Contract Verification

`mcp_contract` (or `session.contract()` / `cassette.contract()`) provides chainable assertions:

- `assert_initialized(expected_protocol_version=None, required_capabilities=())`
- `assert_sequence(expected_methods, exact=False)`
- `assert_call_count(method, count, *, tool_name=None)`
- `assert_no_protocol_errors()` / `assert_no_tool_errors()`
- `assert_all_tools_valid()`
- `assert_tool_arguments_valid(tool_name=None)`
- `assert_tool_outputs_valid(tool_name=None)`
- `ContractVerifier.assert_schema_compatible(baseline_tools, current_tools)`

---

## Pytest CLI & INI Options

- `--mcp-record-mode {none,once,new_episodes,all}` (INI: `mcp_record_mode`)
- `--mcp-cassette-dir PATH` (INI: `mcp_cassette_dir`, default: `<test_dir>/cassettes`)
- `--mcp-strict` / `--no-mcp-strict` (INI: `mcp_strict`, default: `true`)
- `@pytest.mark.mcp_cassette(name=..., record_mode=..., match_on=..., redact_keys=..., strict=..., assert_all_played=..., save_on_error=...)`

---

## License & Maintainer

MIT License — Copyright (c) 2026 [KasenDing](mailto:kasengpt@163.com)
