# Changelog

All notable changes to `pytest-mcp-cassette` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.1] - 2026-12-28

### Added

- `[project.urls]` metadata (`Homepage`, `Repository`, `Issues`, `Changelog`) in `pyproject.toml`.

## [0.1.0] - 2026-12-28

Maintainer: KasenDing <kasengpt@163.com>

### Added

- Deterministic YAML and JSON cassette persistence (`CassetteStore`, `CassetteSession`) with atomic file writes and `save_on_error` safety.
- Record/replay modes (`none`, `once`, `new_episodes`, `all`), JSON-RPC ID normalization and remapping, sequential FIFO vs reusable matching, and readable miss diff diagnostics (`CassetteMissError`, `UnconsumedInteractionsError`).
- Recursive `Redactor` pipeline for sensitive keys, local user paths (including JSON-escaped and UNC Windows paths), custom regex patterns, dot-paths, and custom functions while preserving `tools/list` JSON Schemas.
- Uniform `mcp 1.x` and `mcp 2.x` compatibility layer (`compat.py`) and transport wrappers for `memory`, `stdio`, `streamable_http`, and `asgi` (`ReplayTransport` offline replay without spawning processes or making HTTP requests).
- Stream-level fault injection engine (`FaultInjector`, `FaultRule`) with `LatencyFault`, `JsonRpcErrorFault`, `ToolErrorFault`, `DisconnectFault`, `TimeoutFault`, and `MalformedFrameFault`.
- Protocol and schema contract verification (`ContractVerifier`, `ContractViolationError`) covering handshakes, sequences, call counts, `inputSchema`/`outputSchema` validation, and `assert_schema_compatible` union/type/required diff checks.
- `pytest11` plugin (`plugin.py`) providing `--mcp-record-mode`, `--mcp-cassette-dir`, `--mcp-strict`/`--no-mcp-strict`, `@pytest.mark.mcp_cassette`, and `mcp_cassette`, `mcp_fault_injector`, and `mcp_contract` fixtures.
