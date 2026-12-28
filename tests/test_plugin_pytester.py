"""End-to-end pytest11 plugin tests via pytester (CLI flags, markers, fixtures)."""

from __future__ import annotations

from pathlib import Path

import pytest


def test_help_lists_mcp_cassette_options(pytester: pytest.Pytester) -> None:
    result = pytester.runpytest("--help")
    result.stdout.fnmatch_lines(
        [
            "*--mcp-record-mode*",
            "*--mcp-cassette-dir*",
            "*--mcp-strict*",
            "*--no-mcp-strict*",
        ]
    )


def test_plugin_fixtures_record_replay_faults_and_contract(pytester: pytest.Pytester) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(
        test_sample="""
        from pathlib import Path
        import pytest
        from mcp.client.session import ClientSession
        from pytest_mcp_cassette import JsonRpcErrorFault
        from pytest_mcp_cassette.compat import get_mcp_error_class

        try:
            from mcp.server.mcpserver import MCPServer as ServerFactory
        except ImportError:
            from mcp.server.fastmcp import FastMCP as ServerFactory


        def _make_server():
            srv = ServerFactory("pytester-srv")
            state = {"n": 0}

            @srv.tool()
            def inc(step: int = 1) -> int:
                state["n"] += step
                return state["n"]

            return srv


        @pytest.mark.asyncio
        @pytest.mark.mcp_cassette(name="custom_flow", assert_all_played=True)
        async def test_record_and_replay_with_contract(mcp_cassette, mcp_contract):
            srv = _make_server()
            async with (
                mcp_cassette.memory(srv) as (r, w),
                ClientSession(r, w) as client,
            ):
                await client.initialize()
                await client.list_tools()
                res = await client.call_tool("inc", {"step": 5})
                assert res.content[0].text == "5"

            (
                mcp_contract
                .assert_initialized(required_capabilities=["tools"])
                .assert_sequence(
                    ["initialize", "notifications/initialized", "tools/list", "tools/call"]
                )
                .assert_all_tools_valid()
                .assert_tool_arguments_valid("inc")
                .assert_tool_outputs_valid("inc")
                .assert_no_protocol_errors()
                .assert_no_tool_errors()
            )


        @pytest.mark.asyncio
        @pytest.mark.mcp_cassette(name="custom_flow")
        async def test_fault_injector_fixture(mcp_cassette, mcp_fault_injector):
            mcp_fault_injector.add(
                JsonRpcErrorFault(-32001, "injected via fixture"),
                tool_name="inc",
                on_call=1,
            )
            err_cls = get_mcp_error_class()
            async with (
                mcp_cassette.memory(None) as (r, w),
                ClientSession(r, w) as client,
            ):
                await client.initialize()
                with pytest.raises(err_cls, match="injected via fixture"):
                    await client.call_tool("inc", {"step": 5})
        """
    )

    cassette_dir = pytester.path / "my_cassettes"

    # Pass 1: record custom_flow.yaml and verify fault test works against recorded cassette
    res1 = pytester.runpytest(
        "-vv",
        f"--mcp-cassette-dir={cassette_dir}",
        "--mcp-record-mode=once",
    )
    res1.assert_outcomes(passed=2)
    assert (cassette_dir / "custom_flow.yaml").exists()

    # Pass 2: pure offline replay (--mcp-record-mode=none)
    res2 = pytester.runpytest(
        "-vv",
        f"--mcp-cassette-dir={cassette_dir}",
        "--mcp-record-mode=none",
    )
    res2.assert_outcomes(passed=2)


def test_save_on_error_and_no_mcp_strict_cli(pytester: pytest.Pytester) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(
        test_flags="""
        import pytest
        from mcp.client.session import ClientSession

        try:
            from mcp.server.mcpserver import MCPServer as ServerFactory
        except ImportError:
            from mcp.server.fastmcp import FastMCP as ServerFactory


        def _make_server():
            srv = ServerFactory("flag-srv")

            @srv.tool()
            def greet(name: str) -> str:
                return f"hi {name}"

            return srv


        @pytest.mark.asyncio
        @pytest.mark.mcp_cassette(name="failing_case", save_on_error=False)
        async def test_fail_does_not_save(mcp_cassette):
            async with (
                mcp_cassette.memory(_make_server()) as (r, w),
                ClientSession(r, w) as client,
            ):
                await client.initialize()
                await client.call_tool("greet", {"name": "ada"})
            assert False, "intentional failure"


        @pytest.mark.asyncio
        @pytest.mark.mcp_cassette(name="strict_case")
        async def test_greet_case(mcp_cassette, request):
            arg_val = request.config.getoption("mcp_strict")
            name = "grace" if arg_val is False else "ada"
            async with (
                mcp_cassette.memory(_make_server()) as (r, w),
                ClientSession(r, w) as client,
            ):
                await client.initialize()
                res = await client.call_tool("greet", {"name": name})
                assert res.content[0].text == "hi ada"
        """
    )

    cdir = Path(pytester.path) / "cassettes_out"

    # First run: test_fail_does_not_save fails and MUST NOT write failing_case.yaml;
    # test_greet_case records strict_case.yaml with name='ada'.
    res1 = pytester.runpytest(
        "-vv",
        f"--mcp-cassette-dir={cdir}",
        "--mcp-record-mode=once",
    )
    res1.assert_outcomes(passed=1, failed=1)
    assert not (cdir / "failing_case.yaml").exists()
    assert (cdir / "strict_case.yaml").exists()

    # Second run on test_greet_case with --mcp-record-mode=none and --no-mcp-strict:
    # argument 'grace' differs from 'ada', yet relaxed fallback succeeds!
    res2 = pytester.runpytest(
        "-vv",
        "-k",
        "test_greet_case",
        f"--mcp-cassette-dir={cdir}",
        "--mcp-record-mode=none",
        "--no-mcp-strict",
    )
    res2.assert_outcomes(passed=1)


def test_setup_failure_does_not_persist_empty_cassette(pytester: pytest.Pytester) -> None:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(
        test_setup_fail="""
        import pytest


        @pytest.fixture
        def broken_after_cassette(mcp_cassette):
            raise RuntimeError("fixture setup boom")


        @pytest.mark.mcp_cassette(name="setup_fail_case", save_on_error=False)
        def test_broken_setup(mcp_cassette, broken_after_cassette):
            assert True
        """
    )

    cdir = Path(pytester.path) / "setup_cassettes"
    res = pytester.runpytest("-vv", f"--mcp-cassette-dir={cdir}", "--mcp-record-mode=once")
    res.assert_outcomes(errors=1)
    assert not (cdir / "setup_fail_case.yaml").exists()
