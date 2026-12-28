"""Tests for ContractVerifier protocol, schema, and compatibility assertions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession

from pytest_mcp_cassette import (
    Cassette,
    CassetteSession,
    ContractVerifier,
    ContractViolationError,
    Interaction,
)


def _req(index: int, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"jsonrpc": "2.0", "id": f"req-{index}", "method": method}
    if params is not None:
        out["params"] = params
    return out


def _resp(index: int, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": f"req-{index}", "result": result}


def _valid_cassette() -> Cassette:
    tools_payload = [
        {
            "name": "sum_pair",
            "description": "Sum two integers",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"total": {"type": "integer"}},
                "required": ["total"],
            },
        }
    ]
    return Cassette(
        interactions=[
            Interaction(
                index=0,
                kind="request_response",
                request=_req(0, "initialize", {"protocolVersion": "2025-11-25"}),
                response=_resp(
                    0,
                    {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "calc", "version": "1.0"},
                    },
                ),
            ),
            Interaction(
                index=1,
                kind="client_notification",
                request={"jsonrpc": "2.0", "method": "notifications/initialized"},
            ),
            Interaction(
                index=2,
                kind="request_response",
                request=_req(2, "tools/list"),
                response=_resp(2, {"tools": tools_payload}),
            ),
            Interaction(
                index=3,
                kind="request_response",
                request=_req(
                    3,
                    "tools/call",
                    {"name": "sum_pair", "arguments": {"a": 4, "b": 5}},
                ),
                response=_resp(
                    3,
                    {
                        "content": [{"type": "text", "text": "9"}],
                        "structuredContent": {"total": 9},
                        "isError": False,
                    },
                ),
            ),
        ]
    )


def test_contract_verifier_happy_path_and_chaining() -> None:
    cassette = _valid_cassette()
    verifier = (
        cassette.contract()
        .assert_initialized(
            expected_protocol_version="2025-11-25",
            required_capabilities=["tools", "tools.listChanged"],
        )
        .assert_sequence(
            ["initialize", "notifications/initialized", "tools/list", "tools/call"],
            exact=True,
        )
        .assert_call_count("tools/call", 1, tool_name="sum_pair")
        .assert_no_protocol_errors()
        .assert_no_tool_errors()
        .assert_all_tools_valid()
        .assert_tool_arguments_valid()
        .assert_tool_outputs_valid()
    )
    assert isinstance(verifier, ContractVerifier)


def test_contract_handshake_and_sequence_failures() -> None:
    no_notif = Cassette(
        interactions=[
            Interaction(
                index=0,
                kind="request_response",
                request=_req(0, "initialize"),
                response=_resp(0, {"protocolVersion": "2025-11-25", "capabilities": {}}),
            ),
            Interaction(
                index=1,
                kind="request_response",
                request=_req(1, "tools/list"),
                response=_resp(1, {"tools": []}),
            ),
        ]
    )
    with pytest.raises(ContractViolationError, match="notifications/initialized"):
        no_notif.contract().assert_initialized()

    before_init = Cassette(
        interactions=[
            Interaction(
                index=0,
                kind="request_response",
                request=_req(0, "tools/list"),
                response=_resp(0, {"tools": []}),
            ),
            Interaction(
                index=1,
                kind="request_response",
                request=_req(1, "initialize"),
                response=_resp(1, {"protocolVersion": "2025-11-25", "capabilities": {}}),
            ),
            Interaction(
                index=2,
                kind="client_notification",
                request={"jsonrpc": "2.0", "method": "notifications/initialized"},
            ),
        ]
    )
    with pytest.raises(ContractViolationError, match="before 'initialize'"):
        before_init.contract().assert_initialized()

    c = _valid_cassette()
    with pytest.raises(ContractViolationError, match="Expected protocolVersion"):
        c.contract().assert_initialized(expected_protocol_version="2024-11-05")
    with pytest.raises(ContractViolationError, match="missing required capability"):
        c.contract().assert_initialized(required_capabilities=["resources"])
    with pytest.raises(ContractViolationError, match="missing from subsequence"):
        c.contract().assert_sequence(["initialize", "resources/read"])
    with pytest.raises(ContractViolationError, match="Expected 2 call"):
        c.contract().assert_call_count("tools/call", 2, tool_name="sum_pair")


def test_contract_protocol_and_tool_error_assertions() -> None:
    c = _valid_cassette()
    c.interactions.append(
        Interaction(
            index=4,
            kind="request_response",
            request=_req(4, "tools/call", {"name": "sum_pair", "arguments": {"a": 1, "b": 2}}),
            response={
                "jsonrpc": "2.0",
                "id": "req-4",
                "error": {"code": -32603, "message": "boom"},
            },
        )
    )
    with pytest.raises(ContractViolationError, match="Protocol JSON-RPC error"):
        c.contract().assert_no_protocol_errors()
    with pytest.raises(ContractViolationError, match="Tool execution error"):
        c.contract().assert_no_tool_errors()

    tool_err = _valid_cassette()
    tool_err.interactions[3].response = _resp(
        3, {"content": [{"type": "text", "text": "failed"}], "isError": True}
    )
    tool_err.contract().assert_no_protocol_errors()
    with pytest.raises(ContractViolationError, match="isError=True"):
        tool_err.contract().assert_no_tool_errors()


def test_contract_argument_and_output_schema_validation() -> None:
    bad_args = _valid_cassette()
    bad_args.interactions[3].request = _req(
        3, "tools/call", {"name": "sum_pair", "arguments": {"a": "not-an-int", "b": 5}}
    )
    with pytest.raises(ContractViolationError, match="Invalid arguments"):
        bad_args.contract().assert_tool_arguments_valid("sum_pair")

    bad_out = _valid_cassette()
    bad_out.interactions[3].response = _resp(
        3,
        {
            "content": [{"type": "text", "text": "bad"}],
            "structuredContent": {"total": "wrong-type"},
            "isError": False,
        },
    )
    with pytest.raises(ContractViolationError, match="Invalid structuredContent"):
        bad_out.contract().assert_tool_outputs_valid("sum_pair")

    bad_content = _valid_cassette()
    bad_content.interactions[3].response = _resp(
        3,
        {
            "content": [{"type": "unknown_kind", "text": "oops"}],
            "structuredContent": {"total": 9},
            "isError": False,
        },
    )
    with pytest.raises(ContractViolationError, match="invalid type"):
        bad_content.contract().assert_tool_outputs_valid()


def test_contract_schema_compatibility_checks() -> None:
    baseline = [
        {
            "name": "search",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": ["integer", "null"]},
                },
                "required": ["query"],
            },
        },
        {
            "name": "ping",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]

    # Backward-compatible: adding an optional param + widening integer->number passes
    compatible = [
        {
            "name": "search",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": ["number", "null"]},
                    "filter": {"type": "string"},
                },
                "required": ["query"],
            },
        },
        {
            "name": "ping",
            "inputSchema": {"type": "object", "properties": {}},
        },
    ]
    ContractVerifier.assert_schema_compatible(baseline, compatible)

    # Breaking: removed tool + newly added required prop + narrowed type
    breaking = [
        {
            "name": "search",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query", "limit"],
            },
        }
    ]
    with pytest.raises(ContractViolationError) as exc_info:
        ContractVerifier.assert_schema_compatible(baseline, breaking)
    msg = str(exc_info.value)
    assert "Removed tool: 'ping'" in msg
    assert "added new required input parameter(s): ['limit']" in msg
    assert "narrowed input property 'limit' type" in msg


def test_contract_schema_compatibility_anyof_oneof_unions() -> None:
    base = [
        {
            "name": "union_tool",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "val": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                    "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "mode": {"oneOf": [{"type": "string"}, {"type": "boolean"}]},
                },
            },
        }
    ]

    # Widening union (adding null / number) is compatible
    widened = [
        {
            "name": "union_tool",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "val": {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "null"}]},
                    "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "mode": {
                        "oneOf": [{"type": "string"}, {"type": "boolean"}, {"type": "integer"}]
                    },
                },
            },
        }
    ]
    ContractVerifier.assert_schema_compatible(base, widened)

    # Narrowing anyOf (dropping integer) must fail
    narrowed_val = [
        {
            "name": "union_tool",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "val": {"anyOf": [{"type": "string"}]},
                    "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "mode": {"oneOf": [{"type": "string"}, {"type": "boolean"}]},
                },
            },
        }
    ]
    with pytest.raises(ContractViolationError, match="narrowed input property 'val'"):
        ContractVerifier.assert_schema_compatible(base, narrowed_val)

    # Dropping null option from anyOf (Pydantic optional -> required non-null) must fail
    narrowed_null = [
        {
            "name": "union_tool",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "val": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                    "opt": {"type": "string"},
                    "mode": {"oneOf": [{"type": "string"}, {"type": "boolean"}]},
                },
            },
        }
    ]
    with pytest.raises(ContractViolationError, match="narrowed input property 'opt'"):
        ContractVerifier.assert_schema_compatible(base, narrowed_null)

    # Narrowing oneOf must fail
    narrowed_oneof = [
        {
            "name": "union_tool",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "val": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                    "opt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "mode": {"oneOf": [{"type": "string"}]},
                },
            },
        }
    ]
    with pytest.raises(ContractViolationError, match="narrowed input property 'mode'"):
        ContractVerifier.assert_schema_compatible(base, narrowed_oneof)


@pytest.mark.asyncio
async def test_contract_verifier_against_live_recorded_session(
    tmp_path: Path,
    demo_server: Any,
) -> None:
    cassette_path = tmp_path / "contract_live.yaml"
    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.list_tools()
        await client.call_tool("add", {"a": 10, "b": 15})

        (
            sess.contract()
            .assert_initialized(required_capabilities=["tools"])
            .assert_sequence(
                ["initialize", "notifications/initialized", "tools/list", "tools/call"]
            )
            .assert_all_tools_valid()
            .assert_tool_arguments_valid("add")
            .assert_tool_outputs_valid("add")
            .assert_no_protocol_errors()
            .assert_no_tool_errors()
        )
