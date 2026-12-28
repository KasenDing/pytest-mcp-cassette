"""Tests for cassette YAML/JSON serialization, atomic writes, redaction, and save_on_error."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from pytest_mcp_cassette import (
    Cassette,
    CassetteFormatError,
    CassetteSession,
    CassetteStore,
    Redactor,
)


def _sample_req(idx: int = 1, **extra_params: Any) -> dict[str, Any]:
    params: dict[str, Any] = {
        "name": "fetch",
        "arguments": {"api_key": "secret-xyz", **extra_params},
    }
    return {"jsonrpc": "2.0", "id": idx, "method": "tools/call", "params": params}


def _sample_resp(idx: int = 1, text: str = "ok") -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": idx,
        "result": {"content": [{"type": "text", "text": text}], "isError": False},
    }


def test_yaml_and_json_roundtrip_and_deterministic_order(tmp_path: Path) -> None:
    yaml_path = tmp_path / "sample.yaml"
    json_path = tmp_path / "sample.json"

    with CassetteSession(yaml_path, record_mode="all", deterministic_timestamps=True) as sess:
        sess.set_transport_name("memory")
        sess.record_request_response(
            {
                "jsonrpc": "2.0",
                "id": 99,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "test-client", "version": "1.0"},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 99,
                "result": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "demo", "version": "0.1.0"},
                },
            },
            latency_ms=2.5,
        )

    loaded_yaml = CassetteStore.load(yaml_path)
    assert loaded_yaml.schema_version == "1.0"
    assert loaded_yaml.metadata.recorded_at == "[REDACTED]"
    assert loaded_yaml.metadata.transport == "memory"
    assert loaded_yaml.metadata.server_info == {"name": "demo", "version": "0.1.0"}
    assert loaded_yaml.interactions[0].request is not None
    assert loaded_yaml.interactions[0].request["id"] == "req-0"
    assert loaded_yaml.interactions[0].response is not None
    assert loaded_yaml.interactions[0].response["id"] == "req-0"

    CassetteStore.save(json_path, loaded_yaml)
    loaded_json = CassetteStore.load(json_path)
    assert loaded_json == loaded_yaml

    raw_yaml = yaml_path.read_text(encoding="utf-8")
    assert (
        raw_yaml.index("schema_version:")
        < raw_yaml.index("metadata:")
        < raw_yaml.index("interactions:")
    )


def test_atomic_write_leaves_no_temp_files(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "cassette.yaml"
    CassetteStore.save(target, Cassette())
    entries = os.listdir(target.parent)
    assert entries == ["cassette.yaml"]


def test_redaction_keys_local_paths_custom_patterns_and_fn(tmp_path: Path) -> None:
    win_path = "C:" + "\\Users\\" + "alice\\workspace\\secret.txt"
    json_escaped_win_path = "C:" + "\\\\Users\\\\" + "alice\\\\workspace\\\\secret.txt"
    unc_user_path = "\\\\" + "Users\\" + "alice\\workspace\\secret.txt"
    single_slash_user_path = "\\Users" + "\\alice\\workspace\\secret.txt"
    mac_path = "/Users" + "/alice/workspace/secret.txt"
    linux_path = "/home/alice/workspace/secret.txt"

    redactor = Redactor(
        redact_patterns=[r"sk-[A-Za-z0-9]{8,}"],
        redact_paths=["params.arguments.custom_header"],
        redact_fn=lambda d: {**d, "_custom_scrubbed": True} if "params" in d else d,
    )

    req = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "inspect",
            "arguments": {
                "Authorization": "Bearer secret-token",
                "x-api-key": "top-secret",
                "custom_header": "sensitive-header",
                "win": win_path,
                "json_win": json_escaped_win_path,
                "unc_win": unc_user_path,
                "single_win": single_slash_user_path,
                "mac": mac_path,
                "linux": linux_path,
                "raw_key": "sk-1234567890",
            },
        },
    }
    redacted = redactor.redact_request(req)
    args = redacted["params"]["arguments"]
    assert args["Authorization"] == "[REDACTED]"
    assert args["x-api-key"] == "[REDACTED]"
    assert args["custom_header"] == "[REDACTED]"
    for path_key in ("win", "json_win", "unc_win", "single_win", "mac", "linux"):
        assert "alice" not in args[path_key], f"Leaked username in {path_key}: {args[path_key]}"
        assert "[REDACTED_PATH]" in args[path_key], f"Missing marker in {path_key}"
    assert "C:" not in args["json_win"]
    assert args["raw_key"] == "[REDACTED]"
    assert redacted["_custom_scrubbed"] is True
    # Input dict must not be mutated
    assert req["params"]["arguments"]["Authorization"] == "Bearer secret-token"


def test_save_on_error_controls_persistence(tmp_path: Path) -> None:
    no_save_path = tmp_path / "no_save.yaml"
    with (
        pytest.raises(RuntimeError, match="boom"),
        CassetteSession(no_save_path, record_mode="once", save_on_error=False) as sess,
    ):
        sess.record_request_response(_sample_req(), _sample_resp())
        raise RuntimeError("boom")
    assert not no_save_path.exists()

    save_path = tmp_path / "save_anyway.yaml"
    with (
        pytest.raises(RuntimeError, match="boom"),
        CassetteSession(save_path, record_mode="once", save_on_error=True) as sess,
    ):
        sess.record_request_response(_sample_req(), _sample_resp())
        raise RuntimeError("boom")
    assert save_path.exists()
    loaded = CassetteStore.load(save_path)
    assert len(loaded.interactions) == 1


def test_invalid_cassette_format_raises(tmp_path: Path) -> None:
    bad_version = tmp_path / "bad_ver.yaml"
    bad_version.write_text(
        "schema_version: '2.0'\nmetadata: {}\ninteractions: []\n",
        encoding="utf-8",
    )
    with pytest.raises(CassetteFormatError, match="Unsupported cassette schema_version"):
        CassetteStore.load(bad_version)

    malformed = tmp_path / "broken.json"
    malformed.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(CassetteFormatError, match="Malformed JSON"):
        CassetteStore.load(malformed)
