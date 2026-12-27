#!/usr/bin/env python3
"""Independent interoperability smoke test for the dual-era MCP server.

Drives a *real third-party* MCP client SDK (Python ``mcp`` >= 2.0) against the
Sounio stdio server — the disclosed follow-up from the dual-era integration
handoff, which previously validated the wire contract only through raw
JSON-RPC probes. Deliberately NOT named ``test_*.py`` and NOT part of the
default pytest suite: it requires ``mcp`` >= 2 while the server's own tests
pin ``mcp`` < 2, so it runs in a separate client environment (see README.md
in this directory for the exact two-environment recipe).

Witnesses, on the exact head it is run against:
- modern ``server/discover`` via the SDK's discovery flow returns the dual-era
  supported-version contract and capabilities;
- ``tools/list`` exposes all four tools with JSON Schema input/output schemas;
- a known-good ``sounio_check`` call (positive control) returns
  structuredContent with valid=True and return code 0, proving the compiler
  actually ran in this session — a wrapper that exits non-zero without a
  compiler verdict (for example exit 127) reports the same valid=False with a
  positive return code on the broken fixture, so the negative witness alone
  cannot exclude that setup failure;
- a valid ``sounio_check`` call returns structuredContent (valid=False on the
  broken fixture) with a positive integer compiler return code, proving the
  compiler — not a setup failure — produced the verdict;
- a well-formed call whose arguments violate the inputSchema returns
  isError=True with a diagnostic (recoverable tool error), not a protocol
  error, in both the modern and legacy eras;
- an unknown tool keeps JSON-RPC -32602;
- the legacy ``initialize`` handshake still negotiates 2025-11-25.
"""

from __future__ import annotations

import asyncio
import os
import sys

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import MCPError

# This file lives at tools/mcp/tests/interop/, five levels below the repo root.
REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
)
BROKEN_FIXTURE = "tests/fixtures/broken_dose.sio"
# Known-good fixture pinned by the server's own suite
# (test_sounio_check_hello_is_valid_despite_advisory_warnings).
GOOD_FIXTURE = "tools/mcp/tests/fixtures/mcp_hello.sio"


def server_params() -> StdioServerParameters:
    env = os.environ.copy()
    # The client runs under mcp>=2; the server module itself must import under
    # the server's pinned mcp<2. The caller supplies the server-side path via
    # SOUNIO_MCP_SERVER_PYTHONPATH (see README.md).
    env["PYTHONPATH"] = os.environ.get(
        "SOUNIO_MCP_SERVER_PYTHONPATH",
        os.path.join(REPO_ROOT, "tools", "mcp"),
    )
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "sounio_mcp.server", "--transport", "stdio"],
        env=env,
        cwd=REPO_ROOT,
    )


async def modern_witnesses() -> None:
    async with stdio_client(server_params()) as streams, ClientSession(*streams) as session:
        # Third-party modern discovery: the SDK sends server/discover with the
        # per-request _meta envelope and adopts the result.
        discovered = await session.discover()
        assert "2026-07-28" in discovered.supported_versions, discovered.supported_versions
        assert "2025-11-25" in discovered.supported_versions, discovered.supported_versions
        assert discovered.result_type == "complete"
        assert discovered.instructions
        print("modern discover: supportedVersions =", discovered.supported_versions)

        tools = await session.list_tools()
        names = {tool.name for tool in tools.tools}
        assert names == {"sounio_compile", "sounio_check", "sounio_run", "sounio_test"}, names
        for tool in tools.tools:
            assert tool.input_schema and tool.output_schema, tool.name
        print("modern tools/list: four tools with input/output schemas")

        # Positive control: a known-good source must check clean *through the
        # same session* before the negative witness is accepted. Without it, a
        # compiler setup failure that exits non-zero without a verdict (for
        # example a bin/souc wrapper whose compiler runtime is missing, exit
        # 127) reports valid=False with a positive return code on the broken
        # fixture below and the probe would pass without any compiler run.
        good = await session.call_tool(
            "sounio_check",
            {"source_path": GOOD_FIXTURE},
            read_timeout_seconds=30.0,
        )
        assert good.structured_content is not None
        assert good.structured_content["valid"] is True
        good_returncode = good.structured_content["returncode"]
        assert good_returncode == 0, good_returncode
        assert good.is_error is False
        print(
            "modern positive control: structuredContent.valid =",
            good.structured_content["valid"],
            "compiler returncode =",
            good_returncode,
        )

        check = await session.call_tool(
            "sounio_check",
            {"source_path": BROKEN_FIXTURE},
            read_timeout_seconds=30.0,
        )
        assert check.structured_content is not None
        assert check.structured_content["valid"] is False
        # A positive integer return code proves the compiler actually ran and
        # rejected the fixture: a setup failure (unresolvable source path or
        # missing prebuilt) takes the resolution-error path, which reports the
        # same valid=False but with returncode=None, and must not pass here.
        returncode = check.structured_content["returncode"]
        assert isinstance(returncode, int) and returncode > 0, returncode
        assert check.is_error is False
        print(
            "modern valid call: structuredContent.valid =",
            check.structured_content["valid"],
            "compiler returncode =",
            returncode,
        )

        # Recoverable tool error (P1): valid outer call, invalid inner arguments.
        for arguments in ({}, {"source_path": 42}):
            result = await session.call_tool("sounio_check", arguments)
            assert result.is_error is True, result
            assert result.structured_content is None, result.structured_content
            assert result.content, "expected a text diagnostic"
            print(f"modern invalid arguments {arguments}: isError=True with diagnostic")

        # Unknown tool stays a JSON-RPC protocol error, not a tool result.
        try:
            await session.call_tool("sounio_no_such_tool", {})
        except MCPError as exc:
            assert exc.code == -32602, exc.code
            print("unknown tool: JSON-RPC -32602 (protocol layer preserved)")
        else:
            raise AssertionError("unknown tool did not raise MCPError(-32602)")


async def legacy_witnesses() -> None:
    async with stdio_client(server_params()) as streams, ClientSession(*streams) as session:
        init = await session.initialize()
        assert init.protocol_version == "2025-11-25", init.protocol_version
        print("legacy initialize: protocolVersion =", init.protocol_version)

        tools = await session.list_tools()
        assert {tool.name for tool in tools.tools} == {
            "sounio_compile",
            "sounio_check",
            "sounio_run",
            "sounio_test",
        }
        # Same recoverable-error distinction on the legacy path.
        result = await session.call_tool("sounio_check", {})
        assert result.is_error is True, result
        assert result.structured_content is None
        print("legacy invalid arguments: isError=True with diagnostic")


async def main() -> None:
    await modern_witnesses()
    await legacy_witnesses()
    print("INTEROP_SMOKE_PASS: third-party mcp>=2 client confirms dual-era contract")


if __name__ == "__main__":
    asyncio.run(main())
