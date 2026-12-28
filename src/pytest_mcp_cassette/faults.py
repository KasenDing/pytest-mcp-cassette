"""Stream-level fault injection primitives, rules, and injector for MCP transports."""

from __future__ import annotations

import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import anyio

from pytest_mcp_cassette.compat import is_jsonrpc_request, make_session_message


def _dict_is_subset(subset: dict[str, Any], target: Any) -> bool:
    """Return True if every key/value in subset matches target (recursively for dicts)."""
    if not isinstance(target, dict):
        return False
    for key, expected in subset.items():
        if key not in target:
            return False
        actual = target[key]
        if isinstance(expected, dict):
            if not _dict_is_subset(expected, actual):
                return False
        elif actual != expected:
            return False
    return True


class Fault(Protocol):
    """Protocol implemented by all MCP fault primitives."""

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        """Apply fault during client->server phase.

        Returns (next_payload_or_none, defer_to_server_phase).
        If defer_to_server_phase is True, apply_server will run when the response arrives.
        """
        ...

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        """Apply fault during server->client phase."""
        ...


@dataclass
class LatencyFault:
    """Inject deterministic or jittered artificial latency before delivering a response."""

    delay_ms: float
    jitter_ms: float = 0.0
    seed: int | None = None
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.delay_ms < 0:
            raise ValueError("delay_ms must be >= 0")
        if self.jitter_ms < 0:
            raise ValueError("jitter_ms must be >= 0")
        self._rng = random.Random(self.seed)

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        return payload, True

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        extra = self._rng.uniform(0.0, self.jitter_ms) if self.jitter_ms > 0 else 0.0
        await anyio.sleep((self.delay_ms + extra) / 1000.0)
        return payload


@dataclass
class JsonRpcErrorFault:
    """Short-circuit an MCP request with a synthetic JSON-RPC error response."""

    code: int = -32603
    message: str = "Injected JSON-RPC error"
    data: Any = None

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        if not is_jsonrpc_request(payload):
            return payload, False
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            err["data"] = self.data
        resp = {"jsonrpc": "2.0", "id": payload["id"], "error": err}
        await send_to_client(make_session_message(resp))
        return None, False

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        return payload


@dataclass
class ToolErrorFault:
    """Short-circuit a tools/call request with a CallToolResult(isError=True) response."""

    message: str
    content: list[dict[str, Any]] | None = None
    structured_content: dict[str, Any] | None = None

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        if not is_jsonrpc_request(payload):
            return payload, False
        content_items = (
            list(self.content)
            if self.content is not None
            else [{"type": "text", "text": self.message}]
        )
        result: dict[str, Any] = {"content": content_items, "isError": True}
        if self.structured_content is not None:
            result["structuredContent"] = self.structured_content
        resp = {"jsonrpc": "2.0", "id": payload["id"], "result": result}
        await send_to_client(make_session_message(resp))
        return None, False

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        return payload


@dataclass
class DisconnectFault:
    """Drop the client read stream or inject a transport exception."""

    when: Literal["before_response", "after_request", "mid_stream"] = "before_response"
    exc: Exception | None = None

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        if self.when == "before_response":
            if self.exc is not None:
                await send_to_client(self.exc)
            await close_client_read()
            return None, False
        return payload, True

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        if self.exc is not None:
            await send_to_client(self.exc)
        elif self.when == "mid_stream":
            await send_to_client(ConnectionError("Injected mid-stream disconnect"))
        await close_client_read()
        return None


@dataclass
class TimeoutFault:
    """Stall longer than client timeout or raise TimeoutError directly."""

    delay_seconds: float | None = None
    raise_timeout: bool = False

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        if self.raise_timeout:
            raise TimeoutError("Injected MCP timeout fault")
        return payload, True

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        if self.raise_timeout:
            raise TimeoutError("Injected MCP timeout fault")
        sleep_for = self.delay_seconds if self.delay_seconds is not None else 3600.0
        await anyio.sleep(sleep_for)
        return payload


@dataclass
class MalformedFrameFault:
    """Inject a malformed-frame Exception into ClientSession's read stream."""

    raw_payload: str = "{malformed-json"
    exc: Exception | None = None
    close_after: bool = True

    async def apply_client(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> tuple[dict[str, Any] | None, bool]:
        err = (
            self.exc
            if self.exc is not None
            else ValueError(f"Malformed MCP frame: {self.raw_payload}")
        )
        await send_to_client(err)
        if self.close_after:
            await close_client_read()
        return None, False

    async def apply_server(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        return payload


@dataclass
class FaultRule:
    """Targeted fault trigger rule with Nth-call / cadence / max-trigger scheduling."""

    fault: Fault
    method: str | None = None
    tool_name: str | None = None
    arguments_subset: dict[str, Any] | None = None
    predicate: Callable[[dict[str, Any]], bool] | None = None
    on_call: int | Sequence[int] | None = None
    every_n: int | None = None
    after_n: int | None = None
    max_triggers: int | None = None

    match_count: int = field(default=0, init=False)
    trigger_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.every_n is not None and self.every_n <= 0:
            raise ValueError("every_n must be > 0")
        if self.after_n is not None and self.after_n < 0:
            raise ValueError("after_n must be >= 0")
        if self.max_triggers is not None and self.max_triggers < 0:
            raise ValueError("max_triggers must be >= 0")

    def reset(self) -> None:
        """Reset match and trigger counters."""
        self.match_count = 0
        self.trigger_count = 0

    def matches_payload(self, payload: dict[str, Any]) -> bool:
        """Return True if payload matches all configured target filters."""
        req_method = payload.get("method")
        if self.method is not None and req_method != self.method:
            return False

        params = payload.get("params")
        params_dict = params if isinstance(params, dict) else {}

        if self.tool_name is not None:
            if req_method != "tools/call":
                return False
            if params_dict.get("name") != self.tool_name:
                return False

        if self.arguments_subset is not None:
            args = params_dict.get("arguments")
            if not _dict_is_subset(self.arguments_subset, args):
                return False

        return self.predicate is None or bool(self.predicate(payload))

    def should_trigger(self, payload: dict[str, Any]) -> bool:
        """Evaluate target match and scheduling counters for this message."""
        if not self.matches_payload(payload):
            return False

        self.match_count += 1
        call_idx = self.match_count

        if self.max_triggers is not None and self.trigger_count >= self.max_triggers:
            return False

        if self.on_call is not None:
            allowed = (
                {self.on_call} if isinstance(self.on_call, int) else set(self.on_call)
            )
            if call_idx not in allowed:
                return False

        if self.every_n is not None and (call_idx % self.every_n) != 0:
            return False

        if self.after_n is not None and call_idx <= self.after_n:
            return False

        self.trigger_count += 1
        return True


class FaultInjector:
    """StreamInterceptor that evaluates FaultRules across live and replay MCP transports."""

    def __init__(self, rules: Sequence[FaultRule] = ()) -> None:
        self.rules: list[FaultRule] = list(rules)
        self._pending_server_faults: dict[str | int, list[Fault]] = {}

    def add_rule(self, rule: FaultRule) -> FaultInjector:
        """Append a pre-built FaultRule and return self for chaining."""
        self.rules.append(rule)
        return self

    def add(
        self,
        fault: Fault,
        *,
        method: str | None = None,
        tool_name: str | None = None,
        arguments_subset: dict[str, Any] | None = None,
        predicate: Callable[[dict[str, Any]], bool] | None = None,
        on_call: int | Sequence[int] | None = None,
        every_n: int | None = None,
        after_n: int | None = None,
        max_triggers: int | None = None,
    ) -> FaultInjector:
        """Create and append a FaultRule and return self for chaining."""
        self.rules.append(
            FaultRule(
                fault=fault,
                method=method,
                tool_name=tool_name,
                arguments_subset=arguments_subset,
                predicate=predicate,
                on_call=on_call,
                every_n=every_n,
                after_n=after_n,
                max_triggers=max_triggers,
            )
        )
        return self

    def clear(self) -> None:
        """Remove all rules and pending state."""
        self.rules.clear()
        self._pending_server_faults.clear()

    def reset(self) -> None:
        """Reset trigger counters on all rules without removing them."""
        for rule in self.rules:
            rule.reset()
        self._pending_server_faults.clear()

    @property
    def triggered_count(self) -> int:
        """Total number of times any rule has fired."""
        return sum(rule.trigger_count for rule in self.rules)

    async def on_client_message(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        current: dict[str, Any] | None = payload
        deferred: list[Fault] = []

        for rule in self.rules:
            if current is None:
                break
            if not rule.should_trigger(current):
                continue
            current, defer = await rule.fault.apply_client(
                current,
                send_to_client=send_to_client,
                close_client_read=close_client_read,
            )
            if defer:
                deferred.append(rule.fault)

        if current is not None and deferred and is_jsonrpc_request(current):
            req_id = current["id"]
            self._pending_server_faults.setdefault(req_id, []).extend(deferred)

        return current

    async def on_server_message(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        if request_payload is None or "id" not in request_payload:
            return payload

        # Only consume pending server faults when the final response arrives,
        # not on intermediate notifications sharing the active request.
        if "result" not in payload and "error" not in payload:
            return payload

        req_id = request_payload["id"]
        faults = self._pending_server_faults.pop(req_id, [])
        current: dict[str, Any] | None = payload
        for fault in faults:
            if current is None:
                break
            current = await fault.apply_server(
                current,
                request_payload=request_payload,
                send_to_client=send_to_client,
                close_client_read=close_client_read,
            )
        return current
