"""Cassette persistence (YAML/JSON) and record/replay session state machine."""

from __future__ import annotations

import copy
import json
import os
import re
import sys
import tempfile
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TextIO

if TYPE_CHECKING:
    from pytest_mcp_cassette.contracts import ContractVerifier

import yaml
from pydantic import ValidationError

from pytest_mcp_cassette import __version__
from pytest_mcp_cassette.matching import (
    DEFAULT_MATCH_ON,
    Matcher,
    find_matching_interaction,
    format_miss_error,
    normalize_request_id,
)
from pytest_mcp_cassette.models import (
    SCHEMA_VERSION,
    VALID_RECORD_MODES,
    Cassette,
    CassetteFormat,
    CassetteFormatError,
    CassetteMissError,
    Interaction,
    Metadata,
    RecordMode,
    UnconsumedInteractionsError,
)
from pytest_mcp_cassette.redaction import DEFAULT_REDACT_KEYS, Redactor


class StreamInterceptor(Protocol):
    """Hook interface implemented by FaultInjector and custom stream interceptors."""

    async def on_client_message(
        self,
        payload: dict[str, Any],
        *,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        """Inspect or short-circuit an outgoing client JSON-RPC message."""
        ...

    async def on_server_message(
        self,
        payload: dict[str, Any],
        *,
        request_payload: dict[str, Any] | None,
        send_to_client: Callable[[Any], Awaitable[None]],
        close_client_read: Callable[[], Awaitable[None]],
    ) -> dict[str, Any] | None:
        """Inspect, delay, transform, or drop an incoming server JSON-RPC message."""
        ...


class CassetteStore:
    """Deterministic YAML and JSON loader/saver with atomic disk writes."""

    @staticmethod
    def detect_format(path: Path, fmt: CassetteFormat | None = None) -> CassetteFormat:
        if fmt is not None:
            if fmt not in ("yaml", "json"):
                raise CassetteFormatError(f"Unsupported cassette format: {fmt!r}")
            return fmt
        suffix = path.suffix.lower()
        if suffix == ".json":
            return "json"
        if suffix in (".yaml", ".yml", ""):
            return "yaml"
        raise CassetteFormatError(
            f"Cannot infer cassette format from extension {path.suffix!r}; "
            "pass fmt='yaml' or 'json'."
        )

    @classmethod
    def load(cls, path: Path | str, *, fmt: CassetteFormat | None = None) -> Cassette:
        """Load and validate a Cassette from YAML or JSON."""
        file_path = Path(path)
        detected = cls.detect_format(file_path, fmt)
        try:
            raw_text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CassetteFormatError(f"Failed to read cassette {file_path}: {exc}") from exc

        try:
            data = json.loads(raw_text) if detected == "json" else yaml.safe_load(raw_text)
        except (json.JSONDecodeError, yaml.YAMLError) as exc:
            raise CassetteFormatError(
                f"Malformed {detected.upper()} in cassette {file_path}: {exc}"
            ) from exc

        if not isinstance(data, dict):
            raise CassetteFormatError(
                f"Cassette {file_path} must be a mapping, got {type(data).__name__}."
            )

        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise CassetteFormatError(
                f"Unsupported cassette schema_version {version!r} in {file_path} "
                f"(expected {SCHEMA_VERSION!r})."
            )

        try:
            return Cassette.model_validate(data)
        except ValidationError as exc:
            raise CassetteFormatError(f"Invalid cassette schema in {file_path}: {exc}") from exc

    @classmethod
    def dumps(cls, cassette: Cassette, *, fmt: CassetteFormat = "yaml") -> str:
        """Serialize a Cassette deterministically with stable field order."""
        payload = cassette.model_dump(mode="json")
        if fmt == "json":
            return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        return yaml.safe_dump(
            payload,
            sort_keys=False,
            allow_unicode=True,
            default_flow_style=False,
        )

    @classmethod
    def save(
        cls,
        path: Path | str,
        cassette: Cassette,
        *,
        fmt: CassetteFormat | None = None,
    ) -> None:
        """Persist a Cassette atomically via a temporary file in the target directory."""
        file_path = Path(path)
        detected = cls.detect_format(file_path, fmt)
        serialized = cls.dumps(cassette, fmt=detected)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=file_path.parent,
                prefix=f".{file_path.name}.",
                suffix=".tmp",
                delete=False,
                newline="\n",
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(serialized)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, file_path)
            tmp_path = None
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                with suppress(OSError):
                    os.unlink(tmp_path)


class CassetteSession:
    """Manages cassette loading, matching, recording, redaction, and persistence."""

    def __init__(
        self,
        path: Path | str,
        *,
        record_mode: RecordMode = "once",
        match_on: Sequence[Matcher] = DEFAULT_MATCH_ON,
        sequential: bool = True,
        strict: bool = True,
        assert_all_played: bool = False,
        save_on_error: bool = False,
        deterministic_timestamps: bool = False,
        redactor: Redactor | None = None,
        redact_keys: Sequence[str] = DEFAULT_REDACT_KEYS,
        redact_patterns: Sequence[re.Pattern[str] | str] = (),
        redact_paths: Sequence[str] = (),
        redact_local_paths: bool = True,
        redact_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        fmt: CassetteFormat | None = None,
        interceptors: Sequence[StreamInterceptor] = (),
        transport_name: str = "unknown",
    ) -> None:
        if record_mode not in VALID_RECORD_MODES:
            raise ValueError(
                f"Invalid record_mode {record_mode!r}. Expected one of {VALID_RECORD_MODES}."
            )
        self.path = Path(path)
        self.record_mode: RecordMode = record_mode
        self.match_on: tuple[Matcher, ...] = tuple(match_on)
        self.sequential = sequential
        self.strict = strict
        self.assert_all_played = assert_all_played
        self.save_on_error = save_on_error
        self.deterministic_timestamps = deterministic_timestamps
        self.fmt = fmt
        self.transport_name = transport_name
        self.interceptors: list[StreamInterceptor] = list(interceptors)

        if redactor is not None:
            self.redactor = redactor
        else:
            self.redactor = Redactor(
                redact_keys=redact_keys,
                redact_patterns=redact_patterns,
                redact_paths=redact_paths,
                redact_local_paths=redact_local_paths,
                redact_fn=redact_fn,
            )

        self.cassette = Cassette(
            metadata=Metadata(
                recorded_at="[REDACTED]" if deterministic_timestamps else self._now_iso(),
                transport=transport_name,
                package_version=__version__,
            )
        )
        self.consumed: set[int] = set()
        self._initial_request_indices: list[int] = []
        self._loaded_from_disk: bool = False
        self._dirty: bool = False
        self._opened: bool = False
        self._finalized: bool = False

    @staticmethod
    def _now_iso() -> str:
        now = datetime.now(timezone.utc).replace(microsecond=0)
        return now.isoformat().replace("+00:00", "Z")

    def add_interceptor(self, interceptor: StreamInterceptor) -> None:
        """Attach a stream interceptor (e.g., FaultInjector) to this session."""
        self.interceptors.append(interceptor)

    def contract(self) -> ContractVerifier:
        """Return a ContractVerifier bound to this session's cassette."""
        from pytest_mcp_cassette.contracts import ContractVerifier

        return ContractVerifier(self.cassette)

    def set_transport_name(self, name: str) -> None:
        """Record the active transport name in cassette metadata."""
        self.transport_name = name
        if not self._loaded_from_disk or self.record_mode == "all":
            self.cassette.metadata.transport = name

    @property
    def is_offline_replay(self) -> bool:
        """True when this session should replay purely offline without a live server."""
        if not self._opened:
            self.open()
        if self.record_mode == "none":
            return True
        return bool(self.record_mode == "once" and self._loaded_from_disk)

    @property
    def can_record_new(self) -> bool:
        """True if new interactions can be recorded during this session."""
        if self.record_mode in ("all", "new_episodes"):
            return True
        return bool(self.record_mode == "once" and not self._loaded_from_disk)

    def open(self) -> CassetteSession:
        """Initialize cassette state for the configured record_mode."""
        if self._opened:
            return self
        self._opened = True
        self._finalized = False

        exists = self.path.exists()
        if self.record_mode == "none":
            if not exists:
                raise CassetteMissError(
                    f"Cassette not found at {self.path} while record_mode='none'."
                )
            self.cassette = CassetteStore.load(self.path, fmt=self.fmt)
            self._loaded_from_disk = True
            self._dirty = False
        elif self.record_mode in ("once", "new_episodes"):
            if exists:
                self.cassette = CassetteStore.load(self.path, fmt=self.fmt)
                self._loaded_from_disk = True
                self._dirty = False
            else:
                self._loaded_from_disk = False
                self._dirty = True
        elif self.record_mode == "all":
            self._loaded_from_disk = False
            self._dirty = True

        self._initial_request_indices = [
            i.index
            for i in self.cassette.interactions
            if i.kind == "request_response" and i.request is not None
        ]
        return self

    def handle_client_request(
        self,
        req_payload: dict[str, Any],
    ) -> tuple[bool, Interaction | None]:
        """Resolve an incoming client request against the cassette or defer to live transport.

        Returns (handled_from_cassette, interaction).
        """
        if not self._opened:
            self.open()

        if self.record_mode == "all":
            return False, None
        if self.record_mode == "once" and not self._loaded_from_disk:
            return False, None

        match = find_matching_interaction(
            self.cassette.interactions,
            req_payload,
            consumed=self.consumed,
            match_on=self.match_on,
            sequential=self.sequential,
            redactor=self.redactor,
        )
        if match is not None:
            self.consumed.add(match.index)
            return True, match

        if self.record_mode == "new_episodes":
            return False, None

        # Replay-only ("none" or "once" with existing cassette)
        if not self.strict:
            relaxed = find_matching_interaction(
                self.cassette.interactions,
                req_payload,
                consumed=self.consumed,
                match_on=("method",),
                sequential=self.sequential,
                redactor=self.redactor,
            )
            if relaxed is not None:
                self.consumed.add(relaxed.index)
                return True, relaxed

        raise CassetteMissError(
            format_miss_error(
                req_payload,
                self.cassette.interactions,
                consumed=self.consumed,
                match_on=self.match_on,
                redactor=self.redactor,
            ),
            method=req_payload.get("method"),
            request=copy.deepcopy(req_payload),
        )

    def _update_handshake_metadata(
        self,
        req_payload: dict[str, Any],
        resp_payload: dict[str, Any],
    ) -> None:
        if req_payload.get("method") != "initialize":
            return
        req_params = req_payload.get("params")
        if isinstance(req_params, dict):
            if isinstance(req_params.get("protocolVersion"), str):
                self.cassette.metadata.protocol_version = req_params["protocolVersion"]
            if isinstance(req_params.get("clientInfo"), dict):
                self.cassette.metadata.client_info = copy.deepcopy(req_params["clientInfo"])

        result = resp_payload.get("result")
        if isinstance(result, dict):
            if isinstance(result.get("protocolVersion"), str):
                self.cassette.metadata.protocol_version = result["protocolVersion"]
            if isinstance(result.get("serverInfo"), dict):
                self.cassette.metadata.server_info = copy.deepcopy(result["serverInfo"])

    def record_request_response(
        self,
        req_payload: dict[str, Any],
        resp_payload: dict[str, Any],
        *,
        notifications: Sequence[dict[str, Any]] = (),
        latency_ms: float | None = None,
    ) -> Interaction:
        """Record a completed request/response interaction into the cassette."""
        if not self._opened:
            self.open()

        idx = len(self.cassette.interactions)
        norm_id = normalize_request_id(idx)

        stored_req = copy.deepcopy(req_payload)
        if "id" in stored_req:
            stored_req["id"] = norm_id

        stored_resp = copy.deepcopy(resp_payload)
        if "id" in stored_resp:
            stored_resp["id"] = norm_id

        self._update_handshake_metadata(stored_req, stored_resp)

        raw_interaction = {
            "index": idx,
            "kind": "request_response",
            "request": stored_req,
            "notifications": [copy.deepcopy(n) for n in notifications],
            "response": stored_resp,
            "latency_ms": round(latency_ms, 3) if latency_ms is not None else None,
        }
        redacted = self.redactor.redact_interaction(raw_interaction)
        interaction = Interaction.model_validate(redacted)
        self.cassette.interactions.append(interaction)
        self.consumed.add(idx)
        self._dirty = True
        return interaction

    def record_client_notification(self, notif_payload: dict[str, Any]) -> Interaction:
        """Record an outgoing client JSON-RPC notification."""
        if not self._opened:
            self.open()

        idx = len(self.cassette.interactions)
        raw_interaction = {
            "index": idx,
            "kind": "client_notification",
            "request": copy.deepcopy(notif_payload),
            "notifications": [],
            "response": None,
            "latency_ms": None,
        }
        redacted = self.redactor.redact_interaction(raw_interaction)
        interaction = Interaction.model_validate(redacted)
        self.cassette.interactions.append(interaction)
        self._dirty = True
        return interaction

    def record_server_notification(self, notif_payload: dict[str, Any]) -> Interaction:
        """Record an unsolicited server JSON-RPC notification."""
        if not self._opened:
            self.open()

        idx = len(self.cassette.interactions)
        raw_interaction = {
            "index": idx,
            "kind": "server_notification",
            "request": None,
            "notifications": [copy.deepcopy(notif_payload)],
            "response": None,
            "latency_ms": None,
        }
        redacted = self.redactor.redact_interaction(raw_interaction)
        interaction = Interaction.model_validate(redacted)
        self.cassette.interactions.append(interaction)
        self._dirty = True
        return interaction

    def finalize(self, *, exc: BaseException | None = None) -> None:
        """Verify replay completeness and persist cassette if modified."""
        if self._finalized:
            return
        self._finalized = True

        if exc is None and self.assert_all_played and self._loaded_from_disk:
            unconsumed = [
                i for i in self._initial_request_indices if i not in self.consumed
            ]
            if unconsumed:
                methods: list[str] = []
                for idx in unconsumed:
                    req = self.cassette.interactions[idx].request
                    methods.append(req.get("method", "<unknown>") if req else "<unknown>")
                raise UnconsumedInteractionsError(
                    f"{len(unconsumed)} recorded interaction(s) were not replayed: "
                    f"indices={unconsumed}, methods={methods}",
                    unconsumed_indices=unconsumed,
                    unconsumed_methods=methods,
                )

        if not self._dirty:
            return
        if exc is not None and not self.save_on_error:
            return

        self.cassette.metadata.recorded_at = (
            "[REDACTED]" if self.deterministic_timestamps else self._now_iso()
        )
        redacted_meta = self.redactor.redact_metadata(
            self.cassette.metadata.model_dump(mode="json")
        )
        self.cassette.metadata = Metadata.model_validate(redacted_meta)
        CassetteStore.save(self.path, self.cassette, fmt=self.fmt)

    def __enter__(self) -> CassetteSession:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.finalize(exc=exc_val)

    async def __aenter__(self) -> CassetteSession:
        return self.open()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        self.finalize(exc=exc_val)

    @asynccontextmanager
    async def _managed_lifecycle(self) -> AsyncIterator[None]:
        owns_lifecycle = not self._opened
        if owns_lifecycle:
            self.open()
        exc_caught: BaseException | None = None
        try:
            yield
        except BaseException as exc:
            exc_caught = exc
            raise
        finally:
            if owns_lifecycle:
                self.finalize(exc=exc_caught)

    def memory(
        self,
        server: Any,
        *,
        raise_exceptions: bool = False,
    ) -> AbstractAsyncContextManager[tuple[Any, Any]]:
        """Open an in-memory MCP transport bound to this cassette session."""
        from pytest_mcp_cassette.transports import open_memory_server

        return open_memory_server(server, self, raise_exceptions=raise_exceptions)

    def stdio(
        self,
        server: Any,
        *,
        errlog: TextIO = sys.stderr,
    ) -> AbstractAsyncContextManager[tuple[Any, Any]]:
        """Open a stdio MCP transport bound to this cassette session."""
        from pytest_mcp_cassette.transports import stdio_client

        return stdio_client(server, self, errlog=errlog)

    def streamable_http(
        self,
        url: str,
        *,
        http_client: Any = None,
        terminate_on_close: bool = True,
        **kwargs: Any,
    ) -> AbstractAsyncContextManager[tuple[Any, Any]]:
        """Open a streamable HTTP MCP transport bound to this cassette session."""
        from pytest_mcp_cassette.transports import streamable_http_client

        return streamable_http_client(
            url,
            self,
            http_client=http_client,
            terminate_on_close=terminate_on_close,
            **kwargs,
        )

    def asgi(
        self,
        app: Any,
        *,
        url: str = "http://testserver/mcp",
        headers: dict[str, str] | None = None,
        terminate_on_close: bool = True,
        **kwargs: Any,
    ) -> AbstractAsyncContextManager[tuple[Any, Any]]:
        """Open an in-process ASGI MCP transport bound to this cassette session."""
        from pytest_mcp_cassette.transports import asgi_client

        return asgi_client(
            app,
            self,
            url=url,
            headers=headers,
            terminate_on_close=terminate_on_close,
            **kwargs,
        )

    def wrap(
        self,
        read_stream: Any,
        write_stream: Any,
    ) -> AbstractAsyncContextManager[tuple[Any, Any]]:
        """Wrap an existing (read_stream, write_stream) pair with this cassette session."""
        from pytest_mcp_cassette.transports import wrap_streams

        return wrap_streams(read_stream, write_stream, self)
