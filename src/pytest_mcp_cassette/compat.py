"""Compatibility adapters bridging mcp 1.x and mcp 2.x SDKs."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

from mcp import types
from mcp.shared import exceptions as mcp_exceptions
from mcp.shared.message import SessionMessage
from pydantic import TypeAdapter

_JSONRPC_ADAPTER: TypeAdapter[Any] = TypeAdapter(types.JSONRPCMessage)


def _detect_sdk_major() -> int:
    """Detect whether the installed mcp SDK is 1.x or 2.x+."""
    fields = getattr(types.CallToolResult, "model_fields", {})
    if "is_error" in fields:
        return 2
    return 1


MCP_SDK_MAJOR: int = _detect_sdk_major()


def unwrap_jsonrpc(message: Any) -> dict[str, Any]:
    """Convert an mcp 1.x or 2.x JSONRPCMessage into a plain wire-format dict."""
    inner = message.root if hasattr(message, "root") else message
    if hasattr(inner, "model_dump"):
        data: dict[str, Any] = inner.model_dump(
            by_alias=True,
            mode="json",
            exclude_none=True,
        )
        return data
    if isinstance(inner, dict):
        return dict(inner)
    raise TypeError(f"Unsupported JSON-RPC message object: {type(message)!r}")


def wrap_jsonrpc(payload: dict[str, Any]) -> Any:
    """Validate and construct an mcp 1.x or 2.x JSONRPCMessage from a wire dict."""
    return _JSONRPC_ADAPTER.validate_python(payload)


def make_session_message(payload: dict[str, Any], metadata: Any = None) -> SessionMessage:
    """Build a SessionMessage from a wire-format JSON-RPC dict."""
    return SessionMessage(message=wrap_jsonrpc(payload), metadata=metadata)


def is_jsonrpc_request(payload: dict[str, Any]) -> bool:
    """Return True if payload is a JSON-RPC request (has method and id)."""
    return "method" in payload and "id" in payload and payload["id"] is not None


def is_jsonrpc_notification(payload: dict[str, Any]) -> bool:
    """Return True if payload is a JSON-RPC notification (has method, no id)."""
    return "method" in payload and ("id" not in payload or payload["id"] is None)


def is_jsonrpc_response(payload: dict[str, Any]) -> bool:
    """Return True if payload is a JSON-RPC result or error response."""
    return "id" in payload and ("result" in payload or "error" in payload)


def unwrap_server(server: Any) -> Any:
    """Return the underlying low-level mcp Server for FastMCP (1.x) or MCPServer (2.x)."""
    for attr in ("_mcp_server", "_lowlevel_server"):
        inner = getattr(server, attr, None)
        if inner is not None:
            return inner
    return server


def get_mcp_error_class() -> type[Exception]:
    """Return the SDK's MCP protocol error class (MCPError in 2.x, McpError in 1.x)."""
    err_cls = getattr(mcp_exceptions, "MCPError", None) or getattr(
        mcp_exceptions, "McpError", None
    )
    if err_cls is None:
        return Exception
    return err_cls  # type: ignore[no-any-return]


def get_http_client_module() -> Any:
    """Return httpx2 on mcp 2.x or httpx on mcp 1.x."""
    if MCP_SDK_MAJOR >= 2:
        try:
            import httpx2

            return httpx2
        except ImportError:
            pass
    import httpx  # type: ignore[import-not-found]

    return httpx


def create_asgi_http_client(
    app: Any,
    *,
    base_url: str = "http://testserver",
    headers: dict[str, str] | None = None,
) -> Any:
    """Create an AsyncClient bound to an ASGI app for the installed mcp HTTP stack."""
    http_mod = get_http_client_module()
    transport = http_mod.ASGITransport(app=app)
    return http_mod.AsyncClient(transport=transport, base_url=base_url, headers=headers)


@asynccontextmanager
async def call_streamable_http_client(
    url: str,
    *,
    http_client: Any = None,
    terminate_on_close: bool = True,
    **kwargs: Any,
) -> AsyncIterator[tuple[Any, Any, Any]]:
    """Invoke mcp.client.streamable_http client across 1.x (incl. 1.10+) and 2.x."""
    import mcp.client.streamable_http as sh_mod

    sdk_fn = getattr(sh_mod, "streamable_http_client", None) or getattr(
        sh_mod, "streamablehttp_client", None
    )
    if sdk_fn is None:  # pragma: no cover
        raise ImportError(
            "Installed 'mcp.client.streamable_http' provides neither "
            "'streamable_http_client' nor 'streamablehttp_client'."
        )

    async with sdk_fn(
        url,
        http_client=http_client,
        terminate_on_close=terminate_on_close,
        **kwargs,
    ) as streams:
        if isinstance(streams, Sequence) and len(streams) >= 3:
            yield streams[0], streams[1], streams[2]
        else:
            yield streams[0], streams[1], None


def get_call_tool_is_error(result: Any) -> bool:
    """Read isError / is_error consistently across mcp 1.x, 2.x, and wire dicts."""
    if isinstance(result, dict):
        return bool(result.get("isError", result.get("is_error", False)))
    if hasattr(result, "is_error"):
        return bool(result.is_error)
    return bool(getattr(result, "isError", False))
