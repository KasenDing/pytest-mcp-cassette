"""Core data models and exceptions for pytest-mcp-cassette."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from pytest_mcp_cassette.contracts import ContractVerifier

RecordMode = Literal["none", "once", "new_episodes", "all"]
InteractionKind = Literal[
    "request_response",
    "client_notification",
    "server_notification",
]
CassetteFormat = Literal["yaml", "json"]

VALID_RECORD_MODES: tuple[RecordMode, ...] = ("none", "once", "new_episodes", "all")
SCHEMA_VERSION = "1.0"


class CassetteError(Exception):
    """Base exception for all pytest-mcp-cassette errors."""


class CassetteMissError(CassetteError):
    """Raised when a cassette file or matching interaction cannot be found."""

    def __init__(
        self,
        message: str,
        *,
        method: str | None = None,
        request: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.method = method
        self.request = request


class UnconsumedInteractionsError(CassetteError):
    """Raised when assert_all_played=True and recorded interactions remain unconsumed."""

    def __init__(
        self,
        message: str,
        *,
        unconsumed_indices: list[int] | None = None,
        unconsumed_methods: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.unconsumed_indices = unconsumed_indices or []
        self.unconsumed_methods = unconsumed_methods or []


class CassetteFormatError(CassetteError):
    """Raised when a cassette file cannot be parsed or fails schema validation."""


class Metadata(BaseModel):
    """Metadata recorded alongside cassette interactions."""

    model_config = ConfigDict(extra="allow")

    recorded_at: str = "[REDACTED]"
    transport: str = "unknown"
    protocol_version: str | None = None
    server_info: dict[str, Any] = Field(default_factory=dict)
    client_info: dict[str, Any] = Field(default_factory=dict)
    package_version: str = "0.1.0"


class Interaction(BaseModel):
    """A single recorded MCP JSON-RPC interaction or notification."""

    model_config = ConfigDict(extra="allow")

    index: int
    kind: InteractionKind = "request_response"
    request: dict[str, Any] | None = None
    notifications: list[dict[str, Any]] = Field(default_factory=list)
    response: dict[str, Any] | None = None
    latency_ms: float | None = None


class Cassette(BaseModel):
    """Root cassette document serialized to YAML or JSON."""

    model_config = ConfigDict(extra="allow")

    schema_version: str = SCHEMA_VERSION
    metadata: Metadata = Field(default_factory=Metadata)
    interactions: list[Interaction] = Field(default_factory=list)

    def requests(self, method: str | None = None) -> list[Interaction]:
        """Return interactions that carry a client request or notification."""
        items = [i for i in self.interactions if i.request is not None]
        if method is not None:
            items = [i for i in items if i.request and i.request.get("method") == method]
        return items

    def responses(self, method: str | None = None) -> list[dict[str, Any]]:
        """Return response payloads, optionally filtered by request method."""
        out: list[dict[str, Any]] = []
        for item in self.interactions:
            if item.response is None:
                continue
            if method is not None and (not item.request or item.request.get("method") != method):
                continue
            out.append(item.response)
        return out

    def all_notifications(self) -> list[dict[str, Any]]:
        """Return all server notifications recorded across interactions."""
        notes: list[dict[str, Any]] = []
        for item in self.interactions:
            notes.extend(item.notifications)
        return notes

    def contract(self) -> ContractVerifier:
        """Return a ContractVerifier bound to this cassette."""
        from pytest_mcp_cassette.contracts import ContractVerifier

        return ContractVerifier(self)
