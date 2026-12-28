"""MCP protocol contract verification and schema compatibility checks."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from typing import Any

import jsonschema
from jsonschema import exceptions as js_exceptions
from jsonschema import validators as js_validators

from pytest_mcp_cassette.compat import get_call_tool_is_error
from pytest_mcp_cassette.models import Cassette, Interaction

VALID_MCP_CONTENT_TYPES: frozenset[str] = frozenset(
    {"text", "image", "audio", "resource", "resource_link"}
)


class ContractViolationError(AssertionError):
    """Raised when an MCP session or schema fails a contract assertion."""


def _validate_json_schema(schema: Any, context_label: str) -> None:
    if not isinstance(schema, dict):
        raise ContractViolationError(
            f"{context_label} must be a JSON Schema object, got {type(schema).__name__}."
        )
    try:
        validator_cls = js_validators.validator_for(schema)
        validator_cls.check_schema(schema)
    except js_exceptions.SchemaError as exc:
        raise ContractViolationError(f"{context_label} is not a valid JSON Schema: {exc}") from exc


def _normalize_schema_types(type_spec: Any) -> set[str] | None:
    """Normalize JSON Schema 'type' field into a set of type names (or None if unconstrained)."""
    if type_spec is None:
        return None
    if isinstance(type_spec, str):
        return {"number", "integer"} if type_spec == "number" else {type_spec}
    if isinstance(type_spec, list):
        out: set[str] = set()
        for item in type_spec:
            if isinstance(item, str):
                if item == "number":
                    out.update({"number", "integer"})
                else:
                    out.add(item)
        return out
    return None


def _extract_schema_options(prop: dict[str, Any]) -> tuple[set[str] | None, set[str]]:
    """Extract normalized type options and non-type union branches from a JSON Schema property."""
    type_options: set[str] = set()
    has_type_constraint = False
    non_typed: set[str] = set()

    direct_types = _normalize_schema_types(prop.get("type"))
    if direct_types is not None:
        has_type_constraint = True
        type_options.update(direct_types)

    for union_key in ("anyOf", "oneOf"):
        branches = prop.get(union_key)
        if not isinstance(branches, list):
            continue
        for branch in branches:
            if isinstance(branch, dict):
                branch_types = _normalize_schema_types(branch.get("type"))
                extra_keys = set(branch.keys()) - {"type", "title", "description", "default"}
                if branch_types is not None and not extra_keys:
                    has_type_constraint = True
                    type_options.update(branch_types)
                    continue
            non_typed.add(json.dumps(branch, sort_keys=True, ensure_ascii=False))

    return (type_options if has_type_constraint else None), non_typed


def _is_type_narrowed(old_prop: dict[str, Any], new_prop: dict[str, Any]) -> bool:
    old_types, old_non_typed = _extract_schema_options(old_prop)
    new_types, new_non_typed = _extract_schema_options(new_prop)

    if old_non_typed and not old_non_typed.issubset(new_non_typed):
        # Allow a non-typed branch only if it was replaced by nothing? No, removal narrows.
        return True

    if new_types is None and not new_non_typed:
        return False

    if old_types is None and not old_non_typed:
        return True

    if old_types is not None:
        if new_types is None:
            return not bool(new_non_typed)
        if not old_types.issubset(new_types):
            return True

    return False


def _has_capability(capabilities: dict[str, Any], path: str) -> bool:
    cur: Any = capabilities
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return False
        cur = cur[part]
    return cur is not None


def _validate_content_item(item: Any, idx: int, tool_name: str) -> None:
    if not isinstance(item, dict):
        raise ContractViolationError(
            f"Tool {tool_name!r} content[{idx}] must be an object, got {type(item).__name__}."
        )
    ctype = item.get("type")
    if ctype not in VALID_MCP_CONTENT_TYPES:
        raise ContractViolationError(
            f"Tool {tool_name!r} content[{idx}] has invalid type {ctype!r}; "
            f"expected one of {sorted(VALID_MCP_CONTENT_TYPES)}."
        )
    if ctype == "text" and not isinstance(item.get("text"), str):
        raise ContractViolationError(
            f"Tool {tool_name!r} content[{idx}] of type 'text' must carry string 'text'."
        )
    if ctype in ("image", "audio") and (
        not isinstance(item.get("data"), str) or not isinstance(item.get("mimeType"), str)
    ):
        raise ContractViolationError(
            f"Tool {tool_name!r} content[{idx}] of type {ctype!r} must carry 'data' and 'mimeType'."
        )


class ContractVerifier:
    """Protocol, sequence, and JSON Schema contract assertions over a recorded Cassette."""

    def __init__(self, cassette: Cassette) -> None:
        self.cassette = cassette

    def _ordered_request_interactions(self) -> list[Interaction]:
        return [i for i in self.cassette.interactions if i.request is not None]

    def _collect_tool_schemas(self) -> dict[str, dict[str, Any]]:
        schemas: dict[str, dict[str, Any]] = {}
        for item in self.cassette.interactions:
            if (
                item.kind == "request_response"
                and item.request
                and item.request.get("method") == "tools/list"
                and item.response
                and isinstance(item.response.get("result"), dict)
            ):
                tools = item.response["result"].get("tools", [])
                if isinstance(tools, list):
                    for tool in tools:
                        if isinstance(tool, dict) and isinstance(tool.get("name"), str):
                            schemas[tool["name"]] = tool
        return schemas

    def assert_initialized(
        self,
        expected_protocol_version: str | None = None,
        required_capabilities: Iterable[str] = (),
    ) -> ContractVerifier:
        """Verify initialize succeeded and notifications/initialized preceded operational calls."""
        ordered = self._ordered_request_interactions()
        init_pos: int | None = None
        init_item: Interaction | None = None
        for idx, item in enumerate(ordered):
            if item.request and item.request.get("method") == "initialize":
                init_pos = idx
                init_item = item
                break

        if init_item is None or init_pos is None:
            raise ContractViolationError("No 'initialize' interaction found in cassette.")
        if init_pos != 0:
            preceding = [
                item.request.get("method", "<unknown>") if item.request else "<unknown>"
                for item in ordered[:init_pos]
            ]
            raise ContractViolationError(
                f"Operational interaction(s) {preceding} occurred before 'initialize'."
            )
        if init_item.response is None or "error" in init_item.response:
            raise ContractViolationError(
                f"'initialize' failed or has no response: {init_item.response!r}"
            )
        result = init_item.response.get("result")
        if not isinstance(result, dict):
            raise ContractViolationError("'initialize' response is missing a 'result' object.")

        if expected_protocol_version is not None:
            actual_ver = result.get("protocolVersion")
            if actual_ver != expected_protocol_version:
                raise ContractViolationError(
                    f"Expected protocolVersion {expected_protocol_version!r}, got {actual_ver!r}."
                )

        capabilities = result.get("capabilities")
        caps_dict = capabilities if isinstance(capabilities, dict) else {}
        for cap in required_capabilities:
            if not _has_capability(caps_dict, cap):
                raise ContractViolationError(
                    f"Server capabilities {caps_dict!r} missing required capability {cap!r}."
                )

        # Verify notifications/initialized occurred after initialize and before non-handshake calls
        after_init = ordered[init_pos + 1 :]
        notif_pos: int | None = None
        for offset, item in enumerate(after_init):
            if item.request and item.request.get("method") == "notifications/initialized":
                notif_pos = offset
                break
        if notif_pos is None:
            raise ContractViolationError(
                "Missing 'notifications/initialized' notification after 'initialize'."
            )

        for item in after_init[:notif_pos]:
            method = item.request.get("method") if item.request else None
            if method not in ("ping", "notifications/initialized"):
                raise ContractViolationError(
                    f"Method {method!r} was called before 'notifications/initialized'."
                )
        return self

    def assert_sequence(
        self,
        expected_methods: Sequence[str],
        exact: bool = False,
    ) -> ContractVerifier:
        """Verify ordered JSON-RPC method progression (exact or ordered subsequence)."""
        actual_methods = [
            str(i.request.get("method"))
            for i in self._ordered_request_interactions()
            if i.request is not None
        ]
        expected = list(expected_methods)
        if exact:
            if actual_methods != expected:
                raise ContractViolationError(
                    f"Expected exact method sequence {expected}, got {actual_methods}."
                )
            return self

        pos = 0
        for method in actual_methods:
            if pos < len(expected) and method == expected[pos]:
                pos += 1
        if pos != len(expected):
            missing = expected[pos:]
            raise ContractViolationError(
                f"Method sequence {expected} not satisfied by {actual_methods}; "
                f"missing from subsequence: {missing}."
            )
        return self

    def assert_call_count(
        self,
        method: str,
        count: int,
        *,
        tool_name: str | None = None,
    ) -> ContractVerifier:
        """Verify exact invocation count for a method (and optional tool_name)."""
        matched = 0
        for item in self._ordered_request_interactions():
            if not item.request or item.request.get("method") != method:
                continue
            if tool_name is not None:
                params = item.request.get("params")
                if not isinstance(params, dict) or params.get("name") != tool_name:
                    continue
            matched += 1
        if matched != count:
            target = f"{method}(tool={tool_name!r})" if tool_name is not None else method
            raise ContractViolationError(
                f"Expected {count} call(s) to {target}, observed {matched}."
            )
        return self

    def assert_no_protocol_errors(self) -> ContractVerifier:
        """Fail if any recorded response contains a JSON-RPC error object."""
        errors: list[str] = []
        for item in self.cassette.interactions:
            if item.response and "error" in item.response:
                method = item.request.get("method") if item.request else "<unknown>"
                errors.append(f"[{item.index}] {method}: {item.response['error']!r}")
        if errors:
            raise ContractViolationError(
                "Protocol JSON-RPC error(s) observed:\n  " + "\n  ".join(errors)
            )
        return self

    def assert_no_tool_errors(self) -> ContractVerifier:
        """Fail if any tools/call interaction returned a JSON-RPC error or isError=True."""
        errors: list[str] = []
        for item in self.cassette.interactions:
            if not item.request or item.request.get("method") != "tools/call":
                continue
            params = item.request.get("params")
            tname = params.get("name") if isinstance(params, dict) else "<unknown>"
            if item.response is None:
                continue
            if "error" in item.response:
                errors.append(f"[{item.index}] {tname}: JSON-RPC error {item.response['error']!r}")
                continue
            result = item.response.get("result")
            if isinstance(result, dict) and get_call_tool_is_error(result):
                errors.append(f"[{item.index}] {tname}: tool returned isError=True ({result!r})")
        if errors:
            raise ContractViolationError(
                "Tool execution error(s) observed:\n  " + "\n  ".join(errors)
            )
        return self

    def assert_all_tools_valid(self) -> ContractVerifier:
        """Validate every tool entry from recorded tools/list responses."""
        schemas = self._collect_tool_schemas()
        if not schemas:
            raise ContractViolationError("No tools found in recorded 'tools/list' responses.")

        for name, tool in schemas.items():
            if not name.strip():
                raise ContractViolationError("Encountered tool with empty name in tools/list.")
            if "inputSchema" not in tool:
                raise ContractViolationError(f"Tool {name!r} is missing 'inputSchema'.")
            _validate_json_schema(tool["inputSchema"], f"Tool {name!r} inputSchema")
            if tool.get("outputSchema") is not None:
                _validate_json_schema(tool["outputSchema"], f"Tool {name!r} outputSchema")
        return self

    def assert_tool_arguments_valid(self, tool_name: str | None = None) -> ContractVerifier:
        """Validate recorded tools/call arguments against tools/list inputSchema."""
        schemas = self._collect_tool_schemas()
        if not schemas:
            raise ContractViolationError(
                "Cannot validate tool arguments without a recorded 'tools/list' response."
            )

        for item in self.cassette.interactions:
            if item.kind != "request_response" or not item.request:
                continue
            if item.request.get("method") != "tools/call":
                continue
            params = item.request.get("params")
            if not isinstance(params, dict):
                raise ContractViolationError(f"[{item.index}] tools/call missing 'params' dict.")
            tname = params.get("name")
            if not isinstance(tname, str):
                raise ContractViolationError(f"[{item.index}] tools/call missing string 'name'.")
            if tool_name is not None and tname != tool_name:
                continue
            if tname not in schemas:
                raise ContractViolationError(
                    f"[{item.index}] Called tool {tname!r} is absent from recorded tools/list."
                )

            input_schema = schemas[tname].get("inputSchema")
            _validate_json_schema(input_schema, f"Tool {tname!r} inputSchema")
            args = params.get("arguments")
            args_obj = {} if args is None else args
            try:
                jsonschema.validate(instance=args_obj, schema=input_schema)
            except js_exceptions.ValidationError as exc:
                raise ContractViolationError(
                    f"[{item.index}] Invalid arguments for tool {tname!r}: {exc.message}"
                ) from exc
        return self

    def assert_tool_outputs_valid(self, tool_name: str | None = None) -> ContractVerifier:
        """Validate non-error tools/call content items and structuredContent vs outputSchema."""
        schemas = self._collect_tool_schemas()

        for item in self.cassette.interactions:
            if item.kind != "request_response" or not item.request:
                continue
            if item.request.get("method") != "tools/call":
                continue
            params = item.request.get("params")
            tname = params.get("name") if isinstance(params, dict) else None
            if not isinstance(tname, str):
                continue
            if tool_name is not None and tname != tool_name:
                continue
            if item.response is None or "error" in item.response:
                continue

            result = item.response.get("result")
            if not isinstance(result, dict):
                raise ContractViolationError(
                    f"[{item.index}] Tool {tname!r} response missing 'result' object."
                )
            if get_call_tool_is_error(result):
                continue

            content = result.get("content")
            if not isinstance(content, list):
                raise ContractViolationError(
                    f"[{item.index}] Tool {tname!r} result missing 'content' list."
                )
            for idx, citem in enumerate(content):
                _validate_content_item(citem, idx, tname)

            tool_def = schemas.get(tname)
            output_schema = tool_def.get("outputSchema") if tool_def else None
            if output_schema is not None:
                _validate_json_schema(output_schema, f"Tool {tname!r} outputSchema")
                if "structuredContent" not in result:
                    raise ContractViolationError(
                        f"[{item.index}] Tool {tname!r} declares outputSchema but "
                        "result is missing 'structuredContent'."
                    )
                try:
                    jsonschema.validate(
                        instance=result["structuredContent"],
                        schema=output_schema,
                    )
                except js_exceptions.ValidationError as exc:
                    raise ContractViolationError(
                        f"[{item.index}] Invalid structuredContent for tool {tname!r}: "
                        f"{exc.message}"
                    ) from exc
        return self

    @staticmethod
    def assert_schema_compatible(
        baseline_tools: list[dict[str, Any]],
        current_tools: list[dict[str, Any]],
    ) -> None:
        """Detect breaking MCP tool schema changes between baseline and current tool lists."""
        baseline_map = {t["name"]: t for t in baseline_tools if isinstance(t, dict) and "name" in t}
        current_map = {t["name"]: t for t in current_tools if isinstance(t, dict) and "name" in t}

        issues: list[str] = []

        for name, base_tool in baseline_map.items():
            if name not in current_map:
                issues.append(f"Removed tool: {name!r}")
                continue
            cur_tool = current_map[name]

            base_in = base_tool.get("inputSchema") or {}
            cur_in = cur_tool.get("inputSchema") or {}

            base_req = set(base_in.get("required") or [])
            cur_req = set(cur_in.get("required") or [])
            added_req = sorted(cur_req - base_req)
            if added_req:
                issues.append(
                    f"Tool {name!r} added new required input parameter(s): {added_req}"
                )

            base_props = base_in.get("properties") or {}
            cur_props = cur_in.get("properties") or {}
            for prop_name, base_prop in base_props.items():
                if prop_name not in cur_props:
                    continue
                cur_prop = cur_props[prop_name]
                if (
                    isinstance(base_prop, dict)
                    and isinstance(cur_prop, dict)
                    and _is_type_narrowed(base_prop, cur_prop)
                ):
                    issues.append(
                        f"Tool {name!r} narrowed input property {prop_name!r} type: "
                        f"{base_prop.get('type')!r} -> {cur_prop.get('type')!r}"
                    )

        if issues:
            raise ContractViolationError(
                "Breaking MCP schema compatibility issue(s) detected:\n  " + "\n  ".join(issues)
            )
