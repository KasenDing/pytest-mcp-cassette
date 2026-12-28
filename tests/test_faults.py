"""Tests for all 6 MCP fault primitives, FaultRule scheduling, and live/replay parity."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.client.session import ClientSession

from pytest_mcp_cassette import (
    CassetteSession,
    DisconnectFault,
    FaultInjector,
    FaultRule,
    JsonRpcErrorFault,
    LatencyFault,
    MalformedFrameFault,
    TimeoutFault,
    ToolErrorFault,
)
from pytest_mcp_cassette.compat import get_call_tool_is_error, get_mcp_error_class


def _extract_text(tool_result: Any) -> str:
    return str(tool_result.content[0].text)


def test_fault_rule_targeting_and_scheduling() -> None:
    rule = FaultRule(
        fault=JsonRpcErrorFault(-32000, "rate limit"),
        method="tools/call",
        tool_name="add",
        arguments_subset={"a": 1},
        on_call=[1, 3],
        max_triggers=2,
    )
    non_matching = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "add", "arguments": {"a": 2, "b": 3}},
    }
    matching = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "add", "arguments": {"a": 1, "b": 3}},
    }
    assert not rule.should_trigger(non_matching)
    assert rule.should_trigger(matching)  # call 1 -> trigger 1
    assert not rule.should_trigger(matching)  # call 2 -> skipped
    assert rule.should_trigger(matching)  # call 3 -> trigger 2

    every_rule = FaultRule(
        fault=LatencyFault(1.0),
        method="tools/call",
        every_n=2,
        after_n=2,
        max_triggers=2,
    )
    assert not every_rule.should_trigger(matching)  # 1 (<= after_n)
    assert not every_rule.should_trigger(matching)  # 2 (<= after_n)
    assert not every_rule.should_trigger(matching)  # 3 (3 % 2 != 0)
    assert every_rule.should_trigger(matching)  # 4 -> trigger 1
    assert not every_rule.should_trigger(matching)  # 5
    assert every_rule.should_trigger(matching)  # 6 -> trigger 2
    assert not every_rule.should_trigger(matching)  # 8 -> capped by max_triggers=2


@pytest.mark.asyncio
async def test_jsonrpc_error_and_tool_error_faults_live_and_replay(
    tmp_path: Path,
    demo_server: Any,
) -> None:
    cassette_path = tmp_path / "faults_base.yaml"
    mcp_err_cls = get_mcp_error_class()

    # Record clean baseline cassette with 3 add calls
    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        for idx in range(3):
            res = await client.call_tool("add", {"a": 1, "b": idx})
            assert _extract_text(res) == str(1 + idx)

    # Inject on_call=[1, 2] JsonRpcErrorFault -> calls 1 & 2 fail, call 3 succeeds!
    for mode, srv in (("all", demo_server), ("none", None)):
        inj = FaultInjector().add(
            JsonRpcErrorFault(code=-32000, message="rate limited", data={"retry": True}),
            method="tools/call",
            tool_name="add",
            on_call=[1, 2],
        )
        run_path = tmp_path / f"live_{mode}.yaml" if mode == "all" else cassette_path
        async with (
            CassetteSession(run_path, record_mode=mode, interceptors=[inj]) as sess,  # type: ignore[arg-type]
            sess.memory(srv) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            with pytest.raises(mcp_err_cls, match="rate limited"):
                await client.call_tool("add", {"a": 1, "b": 0})
            with pytest.raises(mcp_err_cls, match="rate limited"):
                await client.call_tool("add", {"a": 1, "b": 1})
            ok = await client.call_tool("add", {"a": 1, "b": 2})
            assert _extract_text(ok) == "3"
        assert inj.triggered_count == 2

    # ToolErrorFault returns CallToolResult(isError=True) in offline replay
    tool_inj = FaultInjector().add(
        ToolErrorFault(message="upstream tool exploded"),
        tool_name="add",
        on_call=1,
    )
    async with (
        CassetteSession(cassette_path, record_mode="none", interceptors=[tool_inj]) as sess,
        sess.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        err_res = await client.call_tool("add", {"a": 1, "b": 0})
        assert get_call_tool_is_error(err_res) is True
        assert _extract_text(err_res) == "upstream tool exploded"


@pytest.mark.asyncio
async def test_latency_and_timeout_faults(tmp_path: Path, demo_server: Any) -> None:
    cassette_path = tmp_path / "latency.yaml"
    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.call_tool("add", {"a": 2, "b": 3})

    # LatencyFault with deterministic seed
    lat_inj = FaultInjector().add(
        LatencyFault(delay_ms=60.0, jitter_ms=20.0, seed=42),
        tool_name="add",
    )
    t0 = time.perf_counter()
    async with (
        CassetteSession(cassette_path, record_mode="none", interceptors=[lat_inj]) as sess,
        sess.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        res = await client.call_tool("add", {"a": 2, "b": 3})
        assert _extract_text(res) == "5"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms >= 50.0

    # TimeoutFault(raise_timeout=True) raises TimeoutError directly
    to_err_inj = FaultInjector().add(TimeoutFault(raise_timeout=True), tool_name="add")
    with pytest.raises(TimeoutError, match="Injected MCP timeout"):
        async with (
            CassetteSession(cassette_path, record_mode="none", interceptors=[to_err_inj]) as sess,
            sess.memory(None) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            await client.call_tool("add", {"a": 2, "b": 3})

    # TimeoutFault(delay_seconds=5.0) stalls past client timeout
    stall_inj = FaultInjector().add(TimeoutFault(delay_seconds=5.0), tool_name="add")
    async with (
        CassetteSession(cassette_path, record_mode="none", interceptors=[stall_inj]) as sess,
        sess.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        with pytest.raises(TimeoutError), anyio.fail_after(0.08):
            await client.call_tool("add", {"a": 2, "b": 3})


@pytest.mark.asyncio
@pytest.mark.parametrize("when", ["before_response", "after_request", "mid_stream"])
async def test_disconnect_fault_variants(
    tmp_path: Path,
    demo_server: Any,
    when: Any,
) -> None:
    cassette_path = tmp_path / f"disc_{when}.yaml"
    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.call_tool("add", {"a": 3, "b": 4})

    seen_excs: list[BaseException] = []

    async def message_handler(msg: Any) -> None:
        if isinstance(msg, Exception):
            seen_excs.append(msg)

    mcp_err_cls = get_mcp_error_class()
    inj = FaultInjector().add(
        DisconnectFault(when=when, exc=ConnectionResetError("peer reset")),
        tool_name="add",
    )
    async with (
        CassetteSession(cassette_path, record_mode="none", interceptors=[inj]) as sess,
        sess.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream, message_handler=message_handler) as client,
    ):
        await client.initialize()
        with pytest.raises(mcp_err_cls):
            await client.call_tool("add", {"a": 3, "b": 4})

    assert len(seen_excs) == 1
    assert isinstance(seen_excs[0], ConnectionResetError)


@pytest.mark.asyncio
async def test_malformed_frame_fault_notifies_handler_and_closes(
    tmp_path: Path,
    demo_server: Any,
) -> None:
    cassette_path = tmp_path / "malformed.yaml"
    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.call_tool("add", {"a": 1, "b": 1})

    captured: list[BaseException] = []

    async def message_handler(msg: Any) -> None:
        if isinstance(msg, Exception):
            captured.append(msg)

    mcp_err_cls = get_mcp_error_class()
    inj = FaultInjector().add(
        MalformedFrameFault(raw_payload="{bad-json", close_after=True),
        tool_name="add",
    )
    async with (
        CassetteSession(cassette_path, record_mode="none", interceptors=[inj]) as sess,
        sess.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream, message_handler=message_handler) as client,
    ):
        await client.initialize()
        with pytest.raises(mcp_err_cls):
            await client.call_tool("add", {"a": 1, "b": 1})

    assert len(captured) == 1
    assert isinstance(captured[0], ValueError)
    assert "{bad-json" in str(captured[0])
