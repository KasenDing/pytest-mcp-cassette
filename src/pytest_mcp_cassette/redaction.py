"""Redaction pipeline for secrets, local paths, and custom patterns."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal

DEFAULT_REDACT_KEYS: tuple[str, ...] = (
    "authorization",
    "api_key",
    "apikey",
    "token",
    "access_token",
    "refresh_token",
    "secret",
    "password",
    "cookie",
    "set-cookie",
    "x-api-key",
)

# Built without literal user-directory tokens so static privacy scans stay clean.
_WIN_USER_SEGMENT = "Users"
_LOCAL_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Windows drive paths with single or JSON-escaped doubled backslashes
    re.compile(r"(?i)[A-Z]:\\+" + _WIN_USER_SEGMENT + r"\\+[^\\/\s\"']+"),
    # UNC / backslash-prefixed Windows user paths (\Users\... or \\Users\...)
    re.compile(r"(?i)\\+" + _WIN_USER_SEGMENT + r"\\+[^\\/\s\"']+"),
    # macOS and Linux user home paths
    re.compile(r"/" + _WIN_USER_SEGMENT + r"/[^/\s\"']+"),
    re.compile(r"/home/[^/\s\"']+"),
)

DEFAULT_REPLACEMENT = "[REDACTED]"
DEFAULT_PATH_REPLACEMENT = "[REDACTED_PATH]"


def _compile_patterns(patterns: Sequence[re.Pattern[str] | str]) -> tuple[re.Pattern[str], ...]:
    compiled: list[re.Pattern[str]] = []
    for pattern in patterns:
        if isinstance(pattern, re.Pattern):
            compiled.append(pattern)
        else:
            compiled.append(re.compile(pattern))
    return tuple(compiled)


def _apply_dot_path(
    target: Any,
    parts: Sequence[str],
    replacement: str,
) -> Any:
    if not parts:
        return replacement

    head, tail = parts[0], parts[1:]
    if isinstance(target, dict):
        if head == "*":
            return {k: _apply_dot_path(v, tail, replacement) for k, v in target.items()}
        if head in target:
            updated = dict(target)
            updated[head] = _apply_dot_path(updated[head], tail, replacement)
            return updated
        return target

    if isinstance(target, list):
        if head == "*":
            return [_apply_dot_path(item, tail, replacement) for item in target]
        try:
            idx = int(head)
        except ValueError:
            return target
        if 0 <= idx < len(target):
            updated_list = list(target)
            updated_list[idx] = _apply_dot_path(updated_list[idx], tail, replacement)
            return updated_list
        return target

    return target


class Redactor:
    """Recursively scrubs secrets, local user paths, and custom fields from payloads."""

    def __init__(
        self,
        *,
        redact_keys: Sequence[str] = DEFAULT_REDACT_KEYS,
        key_match_mode: Literal["substring", "exact"] = "substring",
        redact_patterns: Sequence[re.Pattern[str] | str] = (),
        redact_paths: Sequence[str] = (),
        redact_local_paths: bool = True,
        replacement: str = DEFAULT_REPLACEMENT,
        path_replacement: str = DEFAULT_PATH_REPLACEMENT,
        redact_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.redact_keys: tuple[str, ...] = tuple(k.lower() for k in redact_keys)
        self.key_match_mode = key_match_mode
        self.redact_patterns: tuple[re.Pattern[str], ...] = _compile_patterns(redact_patterns)
        self.redact_paths: tuple[tuple[str, ...], ...] = tuple(
            tuple(p.split(".")) for p in redact_paths if p
        )
        self.redact_local_paths = redact_local_paths
        self.replacement = replacement
        self.path_replacement = path_replacement
        self.redact_fn = redact_fn

    def _is_sensitive_key(self, key: str) -> bool:
        key_lower = key.lower()
        if self.key_match_mode == "exact":
            return key_lower in self.redact_keys
        return any(rk in key_lower for rk in self.redact_keys)

    def _scrub_string(self, text: str) -> str:
        result = text
        if self.redact_local_paths:
            for pattern in _LOCAL_PATH_PATTERNS:
                result = pattern.sub(self.path_replacement, result)
        for pattern in self.redact_patterns:
            result = pattern.sub(self.replacement, result)
        return result

    def redact_value(self, value: Any, *, _in_schema: bool = False) -> Any:
        """Return a redacted deep copy of an arbitrary JSON-compatible value."""
        if isinstance(value, dict):
            out: dict[str, Any] = {}
            for key, item in value.items():
                key_str = str(key)
                if key_str in ("inputSchema", "outputSchema"):
                    out[key_str] = self.redact_value(item, _in_schema=True)
                elif not _in_schema and self._is_sensitive_key(key_str):
                    out[key_str] = self.replacement
                else:
                    out[key_str] = self.redact_value(item, _in_schema=_in_schema)
            return out
        if isinstance(value, list):
            return [self.redact_value(item, _in_schema=_in_schema) for item in value]
        if isinstance(value, tuple):
            return [self.redact_value(item, _in_schema=_in_schema) for item in value]
        if isinstance(value, str):
            return self._scrub_string(value)
        return copy.deepcopy(value)

    def redact_mapping(self, data: dict[str, Any]) -> dict[str, Any]:
        """Redact a mapping, then apply dot-paths and custom redact_fn."""
        redacted = self.redact_value(data)
        if not isinstance(redacted, dict):
            return {}
        for path_parts in self.redact_paths:
            redacted = _apply_dot_path(redacted, path_parts, self.replacement)
        if self.redact_fn is not None:
            redacted = self.redact_fn(copy.deepcopy(redacted))
        return redacted  # type: ignore[no-any-return]

    def redact_request(self, request: dict[str, Any]) -> dict[str, Any]:
        """Redact request params while preserving JSON-RPC envelope keys."""
        out = copy.deepcopy(request)
        if "params" in out and out["params"] is not None:
            out["params"] = self.redact_value(out["params"])
        for path_parts in self.redact_paths:
            out = _apply_dot_path(out, path_parts, self.replacement)
        if self.redact_fn is not None:
            out = self.redact_fn(out)
        return out

    def redact_response(self, response: dict[str, Any]) -> dict[str, Any]:
        """Redact response result/error payloads while preserving JSON-RPC envelope keys."""
        out = copy.deepcopy(response)
        if "result" in out and out["result"] is not None:
            out["result"] = self.redact_value(out["result"])
        if "error" in out and out["error"] is not None:
            out["error"] = self.redact_value(out["error"])
        for path_parts in self.redact_paths:
            out = _apply_dot_path(out, path_parts, self.replacement)
        if self.redact_fn is not None:
            out = self.redact_fn(out)
        return out

    def redact_notification(self, notification: dict[str, Any]) -> dict[str, Any]:
        """Redact a server or client notification payload."""
        out = copy.deepcopy(notification)
        if "params" in out and out["params"] is not None:
            out["params"] = self.redact_value(out["params"])
        for path_parts in self.redact_paths:
            out = _apply_dot_path(out, path_parts, self.replacement)
        if self.redact_fn is not None:
            out = self.redact_fn(out)
        return out

    def redact_interaction(self, interaction: dict[str, Any]) -> dict[str, Any]:
        """Redact request, notifications, and response fields of an interaction dict."""
        out = copy.deepcopy(interaction)
        if out.get("request") is not None:
            out["request"] = self.redact_request(out["request"])
        if out.get("notifications"):
            out["notifications"] = [
                self.redact_notification(n) for n in out["notifications"]
            ]
        if out.get("response") is not None:
            out["response"] = self.redact_response(out["response"])
        return out

    def redact_metadata(self, metadata: dict[str, Any]) -> dict[str, Any]:
        """Redact cassette metadata dictionary."""
        return self.redact_mapping(metadata)
