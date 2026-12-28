"""Pytest plugin providing CLI flags, markers, and MCP cassette/fault/contract fixtures."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest

from pytest_mcp_cassette.cassette import CassetteSession
from pytest_mcp_cassette.contracts import ContractVerifier
from pytest_mcp_cassette.faults import FaultInjector
from pytest_mcp_cassette.matching import DEFAULT_MATCH_ON
from pytest_mcp_cassette.models import VALID_RECORD_MODES, RecordMode
from pytest_mcp_cassette.redaction import DEFAULT_REDACT_KEYS


def _sanitize_node_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return cleaned or "cassette"


def _resolve_cassette_path(
    request: pytest.FixtureRequest,
    marker_kwargs: dict[str, Any],
) -> Path:
    config = request.config
    cli_dir = config.getoption("mcp_cassette_dir")
    ini_dir = str(config.getini("mcp_cassette_dir") or "").strip()

    if cli_dir:
        base_dir = Path(str(cli_dir))
    elif ini_dir:
        ini_path = Path(ini_dir)
        base_dir = ini_path if ini_path.is_absolute() else Path(str(config.rootpath)) / ini_path
    else:
        base_dir = Path(str(request.path)).parent / "cassettes"

    explicit_name = marker_kwargs.get("name")
    if explicit_name:
        name_path = Path(str(explicit_name))
        if name_path.suffix.lower() not in (".yaml", ".yml", ".json"):
            name_path = name_path.with_suffix(".yaml")
        return name_path if name_path.is_absolute() else base_dir / name_path

    return base_dir / f"{_sanitize_node_name(request.node.name)}.yaml"


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register CLI options and INI settings for pytest-mcp-cassette."""
    group = parser.getgroup("mcp-cassette", "MCP Cassette record/replay options")
    group.addoption(
        "--mcp-record-mode",
        action="store",
        dest="mcp_record_mode",
        choices=list(VALID_RECORD_MODES),
        default=None,
        help="MCP cassette record mode: none, once (default), new_episodes, or all.",
    )
    group.addoption(
        "--mcp-cassette-dir",
        action="store",
        dest="mcp_cassette_dir",
        default=None,
        help="Directory where MCP cassette files are stored (default: <test_dir>/cassettes).",
    )
    group.addoption(
        "--mcp-strict",
        action="store_true",
        dest="mcp_strict",
        default=None,
        help="Fail with CassetteMissError on unmatched MCP requests during replay (default).",
    )
    group.addoption(
        "--no-mcp-strict",
        action="store_false",
        dest="mcp_strict",
        help="Allow relaxed method-only fallback matching on unmatched MCP requests.",
    )

    parser.addini(
        "mcp_record_mode",
        help="Default MCP cassette record mode (none, once, new_episodes, all).",
        default="once",
    )
    parser.addini(
        "mcp_cassette_dir",
        help="Default directory for MCP cassette files.",
        default="",
    )
    parser.addini(
        "mcp_strict",
        help="Whether unmatched MCP replay requests fail strictly by default.",
        type="bool",
        default=True,
    )


def pytest_configure(config: pytest.Config) -> None:
    """Register the @pytest.mark.mcp_cassette marker."""
    config.addinivalue_line(
        "markers",
        "mcp_cassette(name=..., record_mode=..., match_on=..., redact_keys=..., "
        "strict=..., assert_all_played=..., save_on_error=...): "
        "configure MCP cassette recording and replay options for a test.",
    )


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(
    item: pytest.Item,
    call: pytest.CallInfo[Any],
) -> Iterator[None]:
    """Attach test phase outcomes so mcp_cassette teardown honors save_on_error."""
    outcome: Any = yield
    report = outcome.get_result()
    reports = getattr(item, "_mcp_cassette_reports", None)
    if reports is None:
        reports = {}
        item._mcp_cassette_reports = reports  # type: ignore[attr-defined]
    reports[report.when] = report


@pytest.fixture
def mcp_fault_injector() -> FaultInjector:
    """Provide a per-test FaultInjector attached automatically to mcp_cassette."""
    return FaultInjector()


@pytest.fixture
def mcp_cassette(
    request: pytest.FixtureRequest,
    mcp_fault_injector: FaultInjector,
) -> Iterator[CassetteSession]:
    """Provide a configured CassetteSession bound to the current test."""
    marker = request.node.get_closest_marker("mcp_cassette")
    marker_kwargs: dict[str, Any] = dict(marker.kwargs) if marker else {}
    if marker and marker.args and "name" not in marker_kwargs:
        marker_kwargs["name"] = marker.args[0]

    config = request.config
    cli_mode = config.getoption("mcp_record_mode")
    ini_mode = str(config.getini("mcp_record_mode") or "once")
    raw_mode = marker_kwargs.get("record_mode") or cli_mode or ini_mode
    record_mode = cast(RecordMode, raw_mode)

    cli_strict = config.getoption("mcp_strict")
    ini_strict = bool(config.getini("mcp_strict"))
    strict = (
        bool(marker_kwargs["strict"])
        if "strict" in marker_kwargs
        else (bool(cli_strict) if cli_strict is not None else ini_strict)
    )

    cassette_path = _resolve_cassette_path(request, marker_kwargs)
    session = CassetteSession(
        cassette_path,
        record_mode=record_mode,
        match_on=marker_kwargs.get("match_on", DEFAULT_MATCH_ON),
        sequential=bool(marker_kwargs.get("sequential", True)),
        strict=strict,
        assert_all_played=bool(marker_kwargs.get("assert_all_played", False)),
        save_on_error=bool(marker_kwargs.get("save_on_error", False)),
        deterministic_timestamps=bool(marker_kwargs.get("deterministic_timestamps", False)),
        redact_keys=marker_kwargs.get("redact_keys", DEFAULT_REDACT_KEYS),
        redact_patterns=marker_kwargs.get("redact_patterns", ()),
        redact_paths=marker_kwargs.get("redact_paths", ()),
        redact_local_paths=bool(marker_kwargs.get("redact_local_paths", True)),
        redact_fn=marker_kwargs.get("redact_fn"),
        fmt=marker_kwargs.get("fmt"),
        interceptors=[mcp_fault_injector],
    )
    session.open()
    try:
        yield session
    finally:
        reports = getattr(request.node, "_mcp_cassette_reports", {})
        call_report = reports.get("call")
        failed = bool(call_report is not None and call_report.failed)
        exc_marker = RuntimeError("Test failed during call phase") if failed else None
        session.finalize(exc=exc_marker)


@pytest.fixture
def mcp_contract(mcp_cassette: CassetteSession) -> ContractVerifier:
    """Provide a ContractVerifier bound to the active mcp_cassette fixture."""
    return ContractVerifier(mcp_cassette.cassette)
