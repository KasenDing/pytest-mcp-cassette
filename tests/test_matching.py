"""Tests for request matching, sequential FIFO replay, strict/miss errors, and record modes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pytest_mcp_cassette import (
    CassetteMissError,
    CassetteSession,
    CassetteStore,
    UnconsumedInteractionsError,
    remap_message_id,
)


def _tool_req(req_id: int | str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }


def _tool_resp(req_id: int | str, text: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {"content": [{"type": "text", "text": text}], "isError": False},
    }


def test_sequential_fifo_replay_and_id_remapping(tmp_path: Path) -> None:
    path = tmp_path / "seq.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(_tool_req(10, "counter", {"k": "a"}), _tool_resp(10, "first"))
        rec.record_request_response(_tool_req(11, "counter", {"k": "a"}), _tool_resp(11, "second"))

    with CassetteSession(path, record_mode="none", sequential=True, assert_all_played=True) as rep:
        handled1, inter1 = rep.handle_client_request(_tool_req(501, "counter", {"k": "a"}))
        handled2, inter2 = rep.handle_client_request(_tool_req(502, "counter", {"k": "a"}))
        assert handled1 and inter1 is not None and inter1.response is not None
        assert handled2 and inter2 is not None and inter2.response is not None

        r1 = remap_message_id(inter1.response, 501)
        r2 = remap_message_id(inter2.response, 502)
        assert r1["id"] == 501
        assert r1["result"]["content"][0]["text"] == "first"
        assert r2["id"] == 502
        assert r2["result"]["content"][0]["text"] == "second"

        with pytest.raises(CassetteMissError, match="already been consumed"):
            rep.handle_client_request(_tool_req(503, "counter", {"k": "a"}))


def test_non_sequential_reusable_matching(tmp_path: Path) -> None:
    path = tmp_path / "reuse.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(_tool_req(1, "add", {"a": 1, "b": 2}), _tool_resp(1, "3"))

    with CassetteSession(path, record_mode="none", sequential=False) as rep:
        _, i1 = rep.handle_client_request(_tool_req(10, "add", {"a": 1, "b": 2}))
        _, i2 = rep.handle_client_request(_tool_req(20, "add", {"a": 1, "b": 2}))
        assert i1 is not None and i2 is not None
        assert i1.index == i2.index == 0


def test_strict_miss_diagnostic_and_relaxed_strict_false(tmp_path: Path) -> None:
    path = tmp_path / "miss.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(_tool_req(1, "add", {"a": 1, "b": 2}), _tool_resp(1, "3"))

    with CassetteSession(path, record_mode="none", strict=True) as rep:
        with pytest.raises(CassetteMissError) as exc_info:
            rep.handle_client_request(_tool_req(2, "add", {"a": 99, "b": 2}))
        msg = str(exc_info.value)
        assert "tools/call" in msg
        assert "arguments:" in msg
        assert "Closest unconsumed candidate" in msg

    with CassetteSession(path, record_mode="none", strict=False) as rep_lenient:
        handled, inter = rep_lenient.handle_client_request(_tool_req(2, "add", {"a": 99, "b": 2}))
        assert handled and inter is not None


def test_assert_all_played_raises_when_unconsumed(tmp_path: Path) -> None:
    path = tmp_path / "unconsumed.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(_tool_req(1, "add", {"a": 1, "b": 2}), _tool_resp(1, "3"))
        rec.record_request_response(_tool_req(2, "add", {"a": 3, "b": 4}), _tool_resp(2, "7"))

    with (
        pytest.raises(UnconsumedInteractionsError) as exc_info,
        CassetteSession(path, record_mode="none", assert_all_played=True) as rep,
    ):
        rep.handle_client_request(_tool_req(10, "add", {"a": 1, "b": 2}))
    assert exc_info.value.unconsumed_indices == [1]


def test_new_episodes_replays_existing_and_records_unmatched(tmp_path: Path) -> None:
    path = tmp_path / "episodes.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(_tool_req(1, "add", {"a": 1, "b": 2}), _tool_resp(1, "3"))

    with CassetteSession(path, record_mode="new_episodes") as sess:
        handled1, inter1 = sess.handle_client_request(_tool_req(10, "add", {"a": 1, "b": 2}))
        assert handled1 and inter1 is not None

        new_req = _tool_req(11, "add", {"a": 5, "b": 6})
        handled2, inter2 = sess.handle_client_request(new_req)
        assert not handled2 and inter2 is None
        sess.record_request_response(new_req, _tool_resp(11, "11"))

    updated = CassetteStore.load(path)
    assert len(updated.interactions) == 2
    assert updated.interactions[1].request is not None
    assert updated.interactions[1].request["params"]["arguments"] == {"a": 5, "b": 6}


def test_redacted_secrets_still_match_on_replay(tmp_path: Path) -> None:
    path = tmp_path / "secrets.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(
            _tool_req(1, "echo_secret", {"api_key": "live-key-1", "note": "hi"}),
            _tool_resp(1, "note=hi"),
        )

    # Replay with a different live secret must still match because incoming request is redacted
    with CassetteSession(path, record_mode="none") as rep:
        handled, inter = rep.handle_client_request(
            _tool_req(2, "echo_secret", {"api_key": "different-key-2", "note": "hi"})
        )
        assert handled and inter is not None


def test_uri_prompt_and_none_missing_cassette(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    with (
        pytest.raises(CassetteMissError, match="record_mode='none'"),
        CassetteSession(missing, record_mode="none"),
    ):
        pass

    path = tmp_path / "res_prompt.yaml"
    with CassetteSession(path, record_mode="all") as rec:
        rec.record_request_response(
            {"jsonrpc": "2.0", "id": 1, "method": "resources/read", "params": {"uri": "demo://a"}},
            {"jsonrpc": "2.0", "id": 1, "result": {"contents": []}},
        )
        rec.record_request_response(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "prompts/get",
                "params": {"name": "greet", "arguments": {"name": "Ada"}},
            },
            {"jsonrpc": "2.0", "id": 2, "result": {"messages": []}},
        )

    with CassetteSession(path, record_mode="none", assert_all_played=True) as rep:
        h1, _ = rep.handle_client_request(
            {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "demo://a"}}
        )
        h2, _ = rep.handle_client_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "prompts/get",
                "params": {"name": "greet", "arguments": {"name": "Ada"}},
            }
        )
        assert h1 and h2
