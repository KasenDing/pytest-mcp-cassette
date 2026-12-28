"""VCR-style deterministic record/replay, fault injection, and contract testing for MCP."""

from __future__ import annotations

__version__ = "0.1.0"

from pytest_mcp_cassette.cassette import CassetteSession, CassetteStore, StreamInterceptor
from pytest_mcp_cassette.contracts import ContractVerifier, ContractViolationError
from pytest_mcp_cassette.faults import (
    DisconnectFault,
    Fault,
    FaultInjector,
    FaultRule,
    JsonRpcErrorFault,
    LatencyFault,
    MalformedFrameFault,
    TimeoutFault,
    ToolErrorFault,
)
from pytest_mcp_cassette.matching import (
    BUILTIN_MATCHERS,
    DEFAULT_MATCH_ON,
    Matcher,
    MatcherFn,
    find_matching_interaction,
    normalize_request_id,
    remap_message_id,
    requests_match,
)
from pytest_mcp_cassette.models import (
    SCHEMA_VERSION,
    VALID_RECORD_MODES,
    Cassette,
    CassetteError,
    CassetteFormat,
    CassetteFormatError,
    CassetteMissError,
    Interaction,
    InteractionKind,
    Metadata,
    RecordMode,
    UnconsumedInteractionsError,
)
from pytest_mcp_cassette.redaction import DEFAULT_REDACT_KEYS, Redactor
from pytest_mcp_cassette.transports import (
    ReplayTransport,
    asgi_client,
    open_memory_server,
    stdio_client,
    streamable_http_client,
    wrap_streams,
)

__all__ = [
    "BUILTIN_MATCHERS",
    "DEFAULT_MATCH_ON",
    "DEFAULT_REDACT_KEYS",
    "SCHEMA_VERSION",
    "VALID_RECORD_MODES",
    "Cassette",
    "CassetteError",
    "CassetteFormat",
    "CassetteFormatError",
    "CassetteMissError",
    "CassetteSession",
    "CassetteStore",
    "ContractVerifier",
    "ContractViolationError",
    "DisconnectFault",
    "Fault",
    "FaultInjector",
    "FaultRule",
    "Interaction",
    "InteractionKind",
    "JsonRpcErrorFault",
    "LatencyFault",
    "MalformedFrameFault",
    "Matcher",
    "MatcherFn",
    "Metadata",
    "RecordMode",
    "Redactor",
    "ReplayTransport",
    "StreamInterceptor",
    "TimeoutFault",
    "ToolErrorFault",
    "UnconsumedInteractionsError",
    "__version__",
    "asgi_client",
    "find_matching_interaction",
    "normalize_request_id",
    "open_memory_server",
    "remap_message_id",
    "requests_match",
    "stdio_client",
    "streamable_http_client",
    "wrap_streams",
]
