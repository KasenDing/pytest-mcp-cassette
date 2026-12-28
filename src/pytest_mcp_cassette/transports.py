"""MCP transport wrappers and offline replay transport for pytest-mcp-cassette."""

from __future__ import annotations

import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import Any, TextIO

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.message import SessionMessage

from pytest_mcp_cassette.cassette import CassetteSession, StreamInterceptor
from pytest_mcp_cassette.compat import (
    call_streamable_http_client,
    create_asgi_http_client,
    get_mcp_error_class,
    is_jsonrpc_notification,
    is_jsonrpc_request,
    is_jsonrpc_response,
    make_session_message,
    unwrap_jsonrpc,
    unwrap_server,
)
from pytest_mcp_cassette.matching import remap_message_id
from pytest_mcp_cassette.models import CassetteError, Interaction


def _is_connection_close_exc(exc: BaseException) -> bool:
    """Return True if exc (or every leaf of an ExceptionGroup) is an MCP connection error."""
    mcp_err_cls = get_mcp_error_class()
    sub_excs = getattr(exc, "exceptions", None)
    if isinstance(sub_excs, tuple) and sub_excs:
        return all(_is_connection_close_exc(sub) for sub in sub_excs)
    return isinstance(exc, mcp_err_cls)


async def _run_client_interceptors(
    interceptors: Sequence[StreamInterceptor],
    payload: dict[str, Any],
    *,
    send_to_client: Callable[[Any], Awaitable[None]],
    close_client_read: Callable[[], Awaitable[None]],
) -> dict[str, Any] | None:
    current: dict[str, Any] | None = payload
    for interceptor in interceptors:
        if current is None:
            return None
        current = await interceptor.on_client_message(
            current,
            send_to_client=send_to_client,
            close_client_read=close_client_read,
        )
    return current


async def _run_server_interceptors(
    interceptors: Sequence[StreamInterceptor],
    payload: dict[str, Any],
    *,
    request_payload: dict[str, Any] | None,
    send_to_client: Callable[[Any], Awaitable[None]],
    close_client_read: Callable[[], Awaitable[None]],
) -> dict[str, Any] | None:
    current: dict[str, Any] | None = payload
    for interceptor in interceptors:
        if current is None:
            return None
        current = await interceptor.on_server_message(
            current,
            request_payload=request_payload,
            send_to_client=send_to_client,
            close_client_read=close_client_read,
        )
    return current


async def _deliver_replayed_interaction(
    interaction: Interaction,
    live_id: str | int,
    *,
    request_payload: dict[str, Any],
    interceptors: Sequence[StreamInterceptor],
    send_to_client: Callable[[Any], Awaitable[None]],
    close_client_read: Callable[[], Awaitable[None]],
) -> None:
    for notif in interaction.notifications:
        filtered = await _run_server_interceptors(
            interceptors,
            notif,
            request_payload=request_payload,
            send_to_client=send_to_client,
            close_client_read=close_client_read,
        )
        if filtered is not None:
            await send_to_client(make_session_message(filtered))

    if interaction.response is not None:
        remapped = remap_message_id(interaction.response, live_id)
        filtered_resp = await _run_server_interceptors(
            interceptors,
            remapped,
            request_payload=request_payload,
            send_to_client=send_to_client,
            close_client_read=close_client_read,
        )
        if filtered_resp is not None:
            await send_to_client(make_session_message(filtered_resp))


class ReplayTransport:
    """Pure in-memory offline MCP replay transport backed by a CassetteSession."""

    def __init__(self, session: CassetteSession) -> None:
        self.session = session

    @asynccontextmanager
    async def connect(
        self,
    ) -> AsyncIterator[
        tuple[
            MemoryObjectReceiveStream[SessionMessage | Exception],
            MemoryObjectSendStream[SessionMessage],
        ]
    ]:
        c2p_send, c2p_recv = anyio.create_memory_object_stream[SessionMessage](100)
        p2c_send, p2c_recv = anyio.create_memory_object_stream[SessionMessage | Exception](100)
        fatal_error: BaseException | None = None

        async def send_to_client(item: Any) -> None:
            await p2c_send.send(item)

        async def close_client_read() -> None:
            await p2c_send.aclose()

        async def replay_loop() -> None:
            nonlocal fatal_error
            try:
                async with c2p_recv:
                    async for item in c2p_recv:
                        payload = unwrap_jsonrpc(item.message)
                        filtered = await _run_client_interceptors(
                            self.session.interceptors,
                            payload,
                            send_to_client=send_to_client,
                            close_client_read=close_client_read,
                        )
                        if filtered is None:
                            continue

                        if is_jsonrpc_request(filtered):
                            _, interaction = self.session.handle_client_request(filtered)
                            if interaction is not None:
                                await _deliver_replayed_interaction(
                                    interaction,
                                    filtered["id"],
                                    request_payload=filtered,
                                    interceptors=self.session.interceptors,
                                    send_to_client=send_to_client,
                                    close_client_read=close_client_read,
                                )
                        elif is_jsonrpc_notification(filtered):
                            # Client notifications (e.g. notifications/initialized) need no reply.
                            continue
            except (CassetteError, TimeoutError) as exc:
                fatal_error = exc
                await close_client_read()
            except anyio.ClosedResourceError:
                pass
            finally:
                with suppress(Exception):
                    await p2c_send.aclose()

        async with p2c_send, c2p_send, p2c_recv, anyio.create_task_group() as tg:
            tg.start_soon(replay_loop)
            try:
                yield p2c_recv, c2p_send
            except BaseException as outer_exc:
                if not (fatal_error is not None and _is_connection_close_exc(outer_exc)):
                    raise
            finally:
                await c2p_send.aclose()
                tg.cancel_scope.cancel()
        if fatal_error is not None:
            raise fatal_error


@asynccontextmanager
async def wrap_streams(
    read_stream: Any,
    write_stream: Any,
    session: CassetteSession,
) -> AsyncIterator[
    tuple[
        MemoryObjectReceiveStream[SessionMessage | Exception],
        MemoryObjectSendStream[SessionMessage],
    ]
]:
    """Wrap live (read_stream, write_stream) with cassette record/replay and interceptors."""
    async with session._managed_lifecycle():
        c2p_send, c2p_recv = anyio.create_memory_object_stream[SessionMessage](100)
        p2c_send, p2c_recv = anyio.create_memory_object_stream[SessionMessage | Exception](100)

        # Maps live JSON-RPC request id -> (request_payload, start_perf_counter, notifications)
        in_flight: dict[str | int, tuple[dict[str, Any], float, list[dict[str, Any]]]] = {}
        fatal_error: BaseException | None = None

        async def send_to_client(item: Any) -> None:
            await p2c_send.send(item)

        async def close_client_read() -> None:
            await p2c_send.aclose()

        async def client_to_server_loop() -> None:
            nonlocal fatal_error
            try:
                async with c2p_recv:
                    async for item in c2p_recv:
                        payload = unwrap_jsonrpc(item.message)
                        filtered = await _run_client_interceptors(
                            session.interceptors,
                            payload,
                            send_to_client=send_to_client,
                            close_client_read=close_client_read,
                        )
                        if filtered is None:
                            continue

                        if is_jsonrpc_request(filtered):
                            handled, interaction = session.handle_client_request(filtered)
                            if handled and interaction is not None:
                                await _deliver_replayed_interaction(
                                    interaction,
                                    filtered["id"],
                                    request_payload=filtered,
                                    interceptors=session.interceptors,
                                    send_to_client=send_to_client,
                                    close_client_read=close_client_read,
                                )
                                continue

                            req_id = filtered["id"]
                            in_flight[req_id] = (filtered, time.perf_counter(), [])
                            out_msg = (
                                item
                                if filtered == payload
                                else make_session_message(filtered, metadata=item.metadata)
                            )
                            await write_stream.send(out_msg)
                        elif is_jsonrpc_notification(filtered):
                            if session.can_record_new:
                                session.record_client_notification(filtered)
                            if not session.is_offline_replay:
                                out_msg = (
                                    item
                                    if filtered == payload
                                    else make_session_message(filtered, metadata=item.metadata)
                                )
                                await write_stream.send(out_msg)
                        else:
                            await write_stream.send(item)
            except (CassetteError, TimeoutError) as exc:
                fatal_error = exc
                await close_client_read()
            except anyio.ClosedResourceError:
                pass

        async def server_to_client_loop() -> None:
            try:
                async for item in read_stream:
                    if isinstance(item, Exception):
                        await p2c_send.send(item)
                        continue

                    payload = unwrap_jsonrpc(item.message)
                    if is_jsonrpc_response(payload):
                        resp_id = payload["id"]
                        req_entry = in_flight.pop(resp_id, None)
                        req_payload = req_entry[0] if req_entry is not None else None
                        if req_entry is not None and session.can_record_new:
                            _, start_t, buffered_notifs = req_entry
                            latency_ms = (time.perf_counter() - start_t) * 1000.0
                            session.record_request_response(
                                req_payload,  # type: ignore[arg-type]
                                payload,
                                notifications=buffered_notifs,
                                latency_ms=latency_ms,
                            )
                        filtered = await _run_server_interceptors(
                            session.interceptors,
                            payload,
                            request_payload=req_payload,
                            send_to_client=send_to_client,
                            close_client_read=close_client_read,
                        )
                        if filtered is not None:
                            out_msg = (
                                item
                                if filtered == payload
                                else make_session_message(filtered, metadata=item.metadata)
                            )
                            await p2c_send.send(out_msg)
                    elif is_jsonrpc_notification(payload):
                        active_req: dict[str, Any] | None = None
                        if in_flight:
                            last_key = next(reversed(in_flight))
                            active_req, _, buffered_notifs = in_flight[last_key]
                            buffered_notifs.append(payload)
                        elif session.can_record_new:
                            session.record_server_notification(payload)

                        filtered = await _run_server_interceptors(
                            session.interceptors,
                            payload,
                            request_payload=active_req,
                            send_to_client=send_to_client,
                            close_client_read=close_client_read,
                        )
                        if filtered is not None:
                            out_msg = (
                                item
                                if filtered == payload
                                else make_session_message(filtered, metadata=item.metadata)
                            )
                            await p2c_send.send(out_msg)
                    else:
                        await p2c_send.send(item)
            except anyio.ClosedResourceError:
                pass
            finally:
                with suppress(Exception):
                    await p2c_send.aclose()

        async with p2c_send, c2p_send, p2c_recv, anyio.create_task_group() as tg:
            tg.start_soon(client_to_server_loop)
            tg.start_soon(server_to_client_loop)
            try:
                yield p2c_recv, c2p_send
            except BaseException as outer_exc:
                if not (fatal_error is not None and _is_connection_close_exc(outer_exc)):
                    raise
            finally:
                await c2p_send.aclose()
                tg.cancel_scope.cancel()
        if fatal_error is not None:
            raise fatal_error


@asynccontextmanager
async def open_memory_server(
    server: Any,
    session: CassetteSession,
    *,
    raise_exceptions: bool = False,
) -> AsyncIterator[
    tuple[
        MemoryObjectReceiveStream[SessionMessage | Exception],
        MemoryObjectSendStream[SessionMessage],
    ]
]:
    """Run an in-memory MCP Server (or replay offline from cassette)."""
    async with session._managed_lifecycle():
        session.set_transport_name("memory")
        if session.is_offline_replay:
            async with ReplayTransport(session).connect() as streams:
                yield streams
            return

        lowlevel = unwrap_server(server)
        captured_cassette_err: CassetteError | TimeoutError | None = None
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            client_read, client_write = client_streams
            srv_read, srv_write = server_streams
            async with anyio.create_task_group() as tg:
                tg.start_soon(
                    lambda: lowlevel.run(
                        srv_read,
                        srv_write,
                        lowlevel.create_initialization_options(),
                        raise_exceptions=raise_exceptions,
                    )
                )
                try:
                    async with wrap_streams(client_read, client_write, session) as wrapped:
                        yield wrapped
                except (CassetteError, TimeoutError) as exc:
                    captured_cassette_err = exc
                finally:
                    tg.cancel_scope.cancel()
        if captured_cassette_err is not None:
            raise captured_cassette_err


@asynccontextmanager
async def stdio_client(
    server: Any,
    session: CassetteSession,
    *,
    errlog: TextIO = sys.stderr,
) -> AsyncIterator[
    tuple[
        MemoryObjectReceiveStream[SessionMessage | Exception],
        MemoryObjectSendStream[SessionMessage],
    ]
]:
    """Connect via mcp.client.stdio.stdio_client (or replay offline without spawning a process)."""
    from mcp.client.stdio import stdio_client as sdk_stdio_client

    async with session._managed_lifecycle():
        session.set_transport_name("stdio")
        if session.is_offline_replay:
            async with ReplayTransport(session).connect() as streams:
                yield streams
            return

        async with (
            sdk_stdio_client(server, errlog=errlog) as (read_stream, write_stream),
            wrap_streams(read_stream, write_stream, session) as wrapped,
        ):
            yield wrapped


@asynccontextmanager
async def streamable_http_client(
    url: str,
    session: CassetteSession,
    *,
    http_client: Any = None,
    terminate_on_close: bool = True,
    **kwargs: Any,
) -> AsyncIterator[
    tuple[
        MemoryObjectReceiveStream[SessionMessage | Exception],
        MemoryObjectSendStream[SessionMessage],
    ]
]:
    """Connect via Streamable HTTP (or replay offline without making HTTP requests)."""
    async with session._managed_lifecycle():
        if session.transport_name == "unknown":
            session.set_transport_name("streamable_http")
        if session.is_offline_replay:
            async with ReplayTransport(session).connect() as streams:
                yield streams
            return

        async with (
            call_streamable_http_client(
                url,
                http_client=http_client,
                terminate_on_close=terminate_on_close,
                **kwargs,
            ) as (read_stream, write_stream, _),
            wrap_streams(read_stream, write_stream, session) as wrapped,
        ):
            yield wrapped


@asynccontextmanager
async def asgi_client(
    app: Any,
    session: CassetteSession,
    *,
    url: str = "http://testserver/mcp",
    headers: dict[str, str] | None = None,
    terminate_on_close: bool = True,
    **kwargs: Any,
) -> AsyncIterator[
    tuple[
        MemoryObjectReceiveStream[SessionMessage | Exception],
        MemoryObjectSendStream[SessionMessage],
    ]
]:
    """Connect to an in-process ASGI MCP app (or replay offline without invoking ASGI)."""
    async with session._managed_lifecycle():
        session.set_transport_name("asgi")
        if session.is_offline_replay:
            async with ReplayTransport(session).connect() as streams:
                yield streams
            return

        base_url = url.split("://", 1)[0] + "://" + url.split("://", 1)[1].split("/", 1)[0]
        async with AsyncExitStack() as stack:
            client = await stack.enter_async_context(
                create_asgi_http_client(app, base_url=base_url, headers=headers)
            )
            wrapped = await stack.enter_async_context(
                streamable_http_client(
                    url,
                    session,
                    http_client=client,
                    terminate_on_close=terminate_on_close,
                    **kwargs,
                )
            )
            yield wrapped
