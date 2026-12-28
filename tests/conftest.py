"""Shared MCP server fixtures (memory, stdio, ASGI) for pytest-mcp-cassette tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio

pytest_plugins = ["pytester"]

try:
    from mcp.server.mcpserver import MCPServer as _ServerFactory
except ImportError:  # mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as _ServerFactory  # type: ignore[no-redef]


def build_demo_server(counter_state: dict[str, int] | None = None) -> Any:
    """Create a real MCP server with tools, resources, and prompts."""
    state = counter_state if counter_state is not None else {"count": 0}
    server = _ServerFactory("demo-mcp-server")

    @server.tool()
    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    @server.tool()
    def next_count(label: str = "step") -> str:
        """Increment and return a stateful invocation counter."""
        state["count"] += 1
        return f"{label}:{state['count']}"

    @server.tool()
    def echo_secret(api_key: str, note: str) -> str:
        """Echo a note while accepting a secret parameter for redaction testing."""
        return f"note={note}"

    @server.resource("demo://info")
    def get_info() -> str:
        """Return static demo info."""
        return "demo-resource-payload"

    @server.prompt()
    def greet(name: str) -> str:
        """Return a greeting prompt."""
        return f"Hello, {name}!"

    return server


class CountingASGIApp:
    """Thin ASGI wrapper that counts invocations while forwarding lifespan and HTTP."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.http_calls = 0

    @property
    def router(self) -> Any:
        return self.inner.router

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") == "http":
            self.http_calls += 1
        await self.inner(scope, receive, send)


@pytest.fixture
def demo_server_state() -> dict[str, int]:
    return {"count": 0}


@pytest.fixture
def demo_server(demo_server_state: dict[str, int]) -> Any:
    return build_demo_server(demo_server_state)


@pytest.fixture
def stdio_server_args() -> list[str]:
    """Command-line arguments to run this file as a standalone MCP stdio server."""
    return [str(Path(__file__).resolve())]


@pytest_asyncio.fixture
async def asgi_mcp_app() -> AsyncIterator[CountingASGIApp]:
    """In-process ASGI Starlette app wrapping a real MCP server with active lifespan."""
    server = build_demo_server()
    try:
        from mcp.server.transport_security import TransportSecuritySettings

        disabled_security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    except ImportError:
        disabled_security = None

    try:
        app = server.streamable_http_app(
            streamable_http_path="/mcp",
            transport_security=disabled_security,
        )
    except TypeError:
        if disabled_security is not None and hasattr(server, "settings"):
            server.settings.transport_security = disabled_security
        app = server.streamable_http_app()

    wrapper = CountingASGIApp(app)
    started = asyncio.Event()
    stop = asyncio.Event()
    startup_error: list[BaseException] = []

    async def _run_lifespan() -> None:
        try:
            async with app.router.lifespan_context(app):
                started.set()
                await stop.wait()
        except BaseException as exc:
            startup_error.append(exc)
            started.set()

    lifespan_task = asyncio.create_task(_run_lifespan())
    await started.wait()
    if startup_error:
        await lifespan_task
        raise startup_error[0]
    try:
        yield wrapper
    finally:
        stop.set()
        await lifespan_task


if __name__ == "__main__":
    srv = build_demo_server()
    if hasattr(srv, "run_stdio_async"):
        asyncio.run(srv.run_stdio_async())
    else:  # pragma: no cover
        srv.run(transport="stdio")
