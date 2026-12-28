"""End-to-end record & offline replay tests across memory, stdio, and ASGI/streamable_http."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters

from pytest_mcp_cassette import CassetteMissError, CassetteSession, CassetteStore


def _extract_text(tool_result: Any) -> str:
    return str(tool_result.content[0].text)


def _server_name(init_result: Any) -> str:
    info = getattr(init_result, "server_info", None) or init_result.serverInfo
    return str(info.name)


@pytest.mark.asyncio
async def test_memory_transport_record_once_and_offline_replay(
    tmp_path: Path,
    demo_server: Any,
    demo_server_state: dict[str, int],
) -> None:
    cassette_path = tmp_path / "memory.yaml"

    # First run: record via live in-memory server
    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        init = await client.initialize()
        assert _server_name(init) == "demo-mcp-server"

        tools = await client.list_tools()
        assert {t.name for t in tools.tools} >= {"add", "next_count", "echo_secret"}

        r1 = await client.call_tool("next_count", {"label": "run"})
        r2 = await client.call_tool("next_count", {"label": "run"})
        assert _extract_text(r1) == "run:1"
        assert _extract_text(r2) == "run:2"

        res = await client.read_resource("demo://info")  # type: ignore[arg-type]
        assert "demo-resource-payload" in str(res.contents[0].text)

        prompt = await client.get_prompt("greet", {"name": "World"})
        assert "Hello, World!" in str(prompt.messages[0].content.text)

    assert cassette_path.exists()
    assert demo_server_state["count"] == 2

    # Second run: offline replay without touching demo_server (passing None proves no server run)
    async with (
        CassetteSession(cassette_path, record_mode="none", assert_all_played=True) as replay_sess,
        replay_sess.memory(None) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.list_tools()
        r1 = await client.call_tool("next_count", {"label": "run"})
        r2 = await client.call_tool("next_count", {"label": "run"})
        assert _extract_text(r1) == "run:1"
        assert _extract_text(r2) == "run:2"
        await client.read_resource("demo://info")  # type: ignore[arg-type]
        await client.get_prompt("greet", {"name": "World"})

    assert demo_server_state["count"] == 2


@pytest.mark.asyncio
async def test_memory_new_episodes_and_strict_miss(
    tmp_path: Path,
    demo_server: Any,
) -> None:
    cassette_path = tmp_path / "episodes_mem.yaml"

    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        r = await client.call_tool("add", {"a": 2, "b": 3})
        assert _extract_text(r) == "5"

    # new_episodes replays initialize/add(2,3) and hits live server only for add(10, 20)
    async with (
        CassetteSession(cassette_path, record_mode="new_episodes") as sess,
        sess.memory(demo_server) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        r1 = await client.call_tool("add", {"a": 2, "b": 3})
        r2 = await client.call_tool("add", {"a": 10, "b": 20})
        assert _extract_text(r1) == "5"
        assert _extract_text(r2) == "30"

    loaded = CassetteStore.load(cassette_path)
    add_calls = [
        i
        for i in loaded.interactions
        if i.request
        and i.request.get("method") == "tools/call"
        and i.request.get("params", {}).get("name") == "add"
    ]
    assert len(add_calls) == 2

    # Strict miss raises CassetteMissError cleanly (not wrapped in ExceptionGroup)
    with pytest.raises(CassetteMissError, match="arguments:"):
        async with (
            CassetteSession(cassette_path, record_mode="none", strict=True) as sess,
            sess.memory(None) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as client,
        ):
            await client.initialize()
            await client.call_tool("add", {"a": 999, "b": 1})


@pytest.mark.asyncio
async def test_stdio_transport_record_and_offline_replay(
    tmp_path: Path,
    stdio_server_args: list[str],
) -> None:
    cassette_path = tmp_path / "stdio.yaml"
    params = StdioServerParameters(command=sys.executable, args=stdio_server_args)

    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.stdio(params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        r1 = await client.call_tool("next_count", {"label": "stdio"})
        r2 = await client.call_tool("echo_secret", {"api_key": "raw-secret", "note": "ok"})
        assert _extract_text(r1) == "stdio:1"
        assert _extract_text(r2) == "note=ok"

    saved = CassetteStore.load(cassette_path)
    assert saved.metadata.transport == "stdio"
    secret_call = next(
        i
        for i in saved.interactions
        if i.request and i.request.get("params", {}).get("name") == "echo_secret"
    )
    assert secret_call.request is not None
    assert secret_call.request["params"]["arguments"]["api_key"] == "[REDACTED]"

    # Offline replay with nonexistent executable proves zero child process is spawned
    bogus_params = StdioServerParameters(
        command="nonexistent-mcp-server-binary-should-not-spawn",
        args=[],
    )
    async with (
        CassetteSession(cassette_path, record_mode="none", assert_all_played=True) as replay_sess,
        replay_sess.stdio(bogus_params) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        r1 = await client.call_tool("next_count", {"label": "stdio"})
        r2 = await client.call_tool("echo_secret", {"api_key": "other-secret", "note": "ok"})
        assert _extract_text(r1) == "stdio:1"
        assert _extract_text(r2) == "note=ok"


@pytest.mark.asyncio
async def test_asgi_and_streamable_http_record_and_offline_replay(
    tmp_path: Path,
    asgi_mcp_app: Any,
) -> None:
    cassette_path = tmp_path / "asgi.yaml"
    assert asgi_mcp_app.http_calls == 0

    async with (
        CassetteSession(cassette_path, record_mode="once") as sess,
        sess.asgi(asgi_mcp_app, url="http://testserver/mcp") as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        tools = await client.list_tools()
        assert any(t.name == "add" for t in tools.tools)
        res = await client.call_tool("add", {"a": 7, "b": 8})
        assert _extract_text(res) == "15"

    calls_after_record = asgi_mcp_app.http_calls
    assert calls_after_record > 0
    saved = CassetteStore.load(cassette_path)
    assert saved.metadata.transport == "asgi"

    # Offline replay via asgi() does not invoke ASGI app at all
    async with (
        CassetteSession(cassette_path, record_mode="none", assert_all_played=True) as replay_sess,
        replay_sess.asgi(asgi_mcp_app, url="http://testserver/mcp") as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.list_tools()
        res = await client.call_tool("add", {"a": 7, "b": 8})
        assert _extract_text(res) == "15"

    assert asgi_mcp_app.http_calls == calls_after_record

    # Offline replay via streamable_http() against an unreachable URL makes zero HTTP requests
    async with (
        CassetteSession(cassette_path, record_mode="none", assert_all_played=True) as http_replay,
        http_replay.streamable_http("http://127.0.0.1:9/unreachable") as (
            read_stream,
            write_stream,
        ),
        ClientSession(read_stream, write_stream) as client,
    ):
        await client.initialize()
        await client.list_tools()
        res = await client.call_tool("add", {"a": 7, "b": 8})
        assert _extract_text(res) == "15"
