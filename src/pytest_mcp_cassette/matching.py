"""Request matching, JSON-RPC ID normalization/remapping, and diff diagnostics."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Sequence
from typing import Any

from pytest_mcp_cassette.models import Interaction
from pytest_mcp_cassette.redaction import Redactor

MatcherFn = Callable[[dict[str, Any], dict[str, Any]], bool]
Matcher = str | MatcherFn

DEFAULT_MATCH_ON: tuple[str, ...] = (
    "method",
    "tool_name",
    "arguments",
    "uri",
    "prompt_name",
)

BUILTIN_MATCHERS: frozenset[str] = frozenset(
    {
        "method",
        "tool_name",
        "arguments",
        "uri",
        "prompt_name",
        "params_exact",
        "protocol_version",
    }
)


def normalize_request_id(index: int) -> str:
    """Return canonical normalized JSON-RPC id for a cassette interaction."""
    return f"req-{index}"


def remap_message_id(message: dict[str, Any], live_id: str | int) -> dict[str, Any]:
    """Return a copy of a JSON-RPC message with its id rewritten to live_id."""
    out = copy.deepcopy(message)
    if "id" in out:
        out["id"] = live_id
    return out


def _extract_matcher_value(matcher_name: str, req: dict[str, Any]) -> Any:
    method = req.get("method")
    params = req.get("params")
    params_dict = params if isinstance(params, dict) else {}

    if matcher_name == "method":
        return method
    if matcher_name == "tool_name":
        return params_dict.get("name") if method == "tools/call" else None
    if matcher_name == "arguments":
        return params_dict.get("arguments") if method == "tools/call" else None
    if matcher_name == "uri":
        return params_dict.get("uri") if method == "resources/read" else None
    if matcher_name == "prompt_name":
        return params_dict.get("name") if method == "prompts/get" else None
    if matcher_name == "params_exact":
        return params
    if matcher_name == "protocol_version":
        return params_dict.get("protocolVersion") if method == "initialize" else None
    raise ValueError(
        f"Unknown matcher {matcher_name!r}. Valid built-in matchers: {sorted(BUILTIN_MATCHERS)}"
    )


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def requests_match(
    recorded_req: dict[str, Any],
    incoming_req: dict[str, Any],
    match_on: Sequence[Matcher] = DEFAULT_MATCH_ON,
) -> tuple[bool, list[str]]:
    """Compare a recorded request against an incoming request under match_on rules."""
    reasons: list[str] = []
    for matcher in match_on:
        if callable(matcher):
            name = getattr(matcher, "__name__", "custom_matcher")
            try:
                ok = bool(matcher(recorded_req, incoming_req))
            except Exception as exc:  # pragma: no cover - defensive
                ok = False
                reasons.append(f"{name}: raised {exc!r}")
                continue
            if not ok:
                reasons.append(f"{name}: predicate returned False")
            continue

        expected_val = _extract_matcher_value(matcher, recorded_req)
        actual_val = _extract_matcher_value(matcher, incoming_req)
        if expected_val != actual_val:
            reasons.append(
                f"{matcher}: expected {_canonical_json(expected_val)}, "
                f"got {_canonical_json(actual_val)}"
            )
    return (len(reasons) == 0), reasons


def prepare_incoming_for_match(
    incoming_req: dict[str, Any],
    redactor: Redactor | None = None,
) -> dict[str, Any]:
    """Normalize an incoming live request so redacted secrets/paths match recorded entries."""
    if redactor is None:
        return copy.deepcopy(incoming_req)
    return redactor.redact_request(incoming_req)


def find_matching_interaction(
    interactions: Sequence[Interaction],
    incoming_req: dict[str, Any],
    *,
    consumed: set[int],
    match_on: Sequence[Matcher] = DEFAULT_MATCH_ON,
    sequential: bool = True,
    redactor: Redactor | None = None,
) -> Interaction | None:
    """Find the first matching request_response interaction in FIFO or reusable order."""
    prepared_req = prepare_incoming_for_match(incoming_req, redactor=redactor)
    for interaction in interactions:
        if interaction.kind != "request_response" or interaction.request is None:
            continue
        if sequential and interaction.index in consumed:
            continue
        matched, _ = requests_match(interaction.request, prepared_req, match_on=match_on)
        if matched:
            return interaction
    return None


def _summarize_request(req: dict[str, Any]) -> str:
    method = req.get("method", "<unknown>")
    params = req.get("params")
    if isinstance(params, dict):
        if method == "tools/call":
            args_json = _canonical_json(params.get("arguments"))
            return f"{method}(name={params.get('name')!r}, arguments={args_json})"
        if method == "resources/read":
            return f"{method}(uri={params.get('uri')!r})"
        if method == "prompts/get":
            args_json = _canonical_json(params.get("arguments"))
            return f"{method}(name={params.get('name')!r}, arguments={args_json})"
    return f"{method}(params={_canonical_json(params)})"


def format_miss_error(
    incoming_req: dict[str, Any],
    interactions: Sequence[Interaction],
    *,
    consumed: set[int],
    match_on: Sequence[Matcher] = DEFAULT_MATCH_ON,
    redactor: Redactor | None = None,
) -> str:
    """Format a readable diagnostic message explaining why no recorded interaction matched."""
    prepared = prepare_incoming_for_match(incoming_req, redactor=redactor)
    matcher_labels = [
        m if isinstance(m, str) else getattr(m, "__name__", "<callable>") for m in match_on
    ]
    lines = [
        f"No matching MCP interaction found for {_summarize_request(prepared)}.",
        f"Active match_on: {matcher_labels}",
    ]

    candidates = [
        i
        for i in interactions
        if i.kind == "request_response" and i.request is not None and i.index not in consumed
    ]
    if not candidates:
        all_req_resps = [
            i for i in interactions if i.kind == "request_response" and i.request is not None
        ]
        if not all_req_resps:
            lines.append("Cassette contains 0 request_response interactions.")
        else:
            lines.append(
                f"All {len(all_req_resps)} recorded request_response interactions "
                "have already been consumed."
            )
        return "\n".join(lines)

    # Prefer candidates sharing the same method for the clearest diff
    same_method = [
        c for c in candidates if c.request and c.request.get("method") == prepared.get("method")
    ]
    to_show = (same_method or candidates)[:3]
    lines.append("Closest unconsumed candidate(s):")
    for cand in to_show:
        assert cand.request is not None
        _, reasons = requests_match(cand.request, prepared, match_on=match_on)
        lines.append(f"  - [index={cand.index}] {_summarize_request(cand.request)}")
        for reason in reasons:
            lines.append(f"      diff: {reason}")
    return "\n".join(lines)
