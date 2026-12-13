from __future__ import annotations

import json
import os
import sys
from datetime import timedelta

import pytest
from jsonschema import Draft202012Validator
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from sounio_mcp.server import _dispatch_jsonrpc_line, _tool_descriptors


def test_one_shot_jsonrpc_returns_structured_content() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "sounio_check",
                    "arguments": {"source_path": "tests/fixtures/broken_dose.sio"},
                },
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["structuredContent"]["valid"] is False
    text_payload = json.loads(result["content"][0]["text"])
    assert text_payload["diagnostic_schema"] == "sounio.diagnostic.v1"


def test_jsonrpc_initialized_notification_is_silent() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    assert response is None


@pytest.mark.asyncio
async def test_mcp_python_client_can_call_tools_and_resources() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        item for item in [os.getcwd() + "/tools/mcp", *sys.path] if item
    )
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "sounio_mcp.server", "--transport", "stdio"],
        env=env,
        cwd=os.getcwd(),
    )

    async with stdio_client(params) as streams, ClientSession(*streams) as session:
            init = await session.initialize()
            assert init.serverInfo.name == "sounio-compiler"

            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} == {
                "sounio_compile",
                "sounio_check",
                "sounio_run",
                "sounio_test",
            }

            check = await session.call_tool(
                "sounio_check",
                {"source_path": "tests/fixtures/broken_dose.sio"},
                read_timeout_seconds=timedelta(seconds=15),
            )
            assert check.structuredContent is not None
            assert check.structuredContent["valid"] is False

            templates = await session.list_resource_templates()
            assert {item.uriTemplate for item in templates.resourceTemplates} == {
                "sounio://stdlib/{module}",
                "sounio://errors/{error_code}",
            }

            resource = await session.read_resource("sounio://errors/E070")
            assert resource.contents
            assert "E070" in resource.contents[0].text


def _modern_meta(version: str = "2026-07-28") -> dict[str, object]:
    return {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientInfo": {"name": "protocol-test", "version": "1.0"},
        "io.modelcontextprotocol/clientCapabilities": {},
    }


def test_server_discover_returns_dual_era_contract() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": "discover-1",
                "method": "server/discover",
                "params": {"_meta": _modern_meta()},
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["resultType"] == "complete"
    assert result["supportedVersions"] == ["2026-07-28", "2025-11-25"]
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "sounio-compiler"
    assert result["capabilities"]["tools"] == {"listChanged": False}
    assert result["ttlMs"] == 3_600_000
    assert result["cacheScope"] == "public"


def test_modern_unknown_protocol_version_returns_supported_versions() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/list",
                "params": {"_meta": _modern_meta("1900-01-01")},
            }
        )
    )
    assert response is not None
    error = response["error"]
    assert error["code"] == -32022
    assert error["message"] == "Unsupported protocol version"
    assert error["data"] == {
        "supported": ["2026-07-28", "2025-11-25"],
        "requested": "1900-01-01",
    }


def test_modern_request_requires_client_metadata() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                    }
                },
            }
        )
    )
    assert response is not None
    assert response["error"]["code"] == -32602


def test_modern_tools_list_and_call_include_result_type_and_schemas() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/list",
                "params": {"_meta": _modern_meta()},
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["resultType"] == "complete"
    tools = {tool["name"]: tool for tool in result["tools"]}
    assert set(tools) == {"sounio_compile", "sounio_check", "sounio_run", "sounio_test"}
    for tool in tools.values():
        Draft202012Validator.check_schema(tool["inputSchema"])
        Draft202012Validator.check_schema(tool["outputSchema"])

    call = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": "sounio_check",
                    "arguments": {"source_path": "tests/fixtures/broken_dose.sio"},
                },
            }
        )
    )
    assert call is not None
    result = call["result"]
    assert result["resultType"] == "complete"
    assert result["isError"] is False
    Draft202012Validator(tools["sounio_check"]["outputSchema"]).validate(
        result["structuredContent"]
    )


def test_unknown_tool_is_invalid_params() -> None:
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {"_meta": _modern_meta(), "name": "missing", "arguments": {}},
            }
        )
    )
    assert response is not None
    assert response["error"]["code"] == -32602


@pytest.mark.parametrize("tool_name", ["sounio_run", "sounio_compile"])
def test_tool_execution_errors_set_iserror(monkeypatch: pytest.MonkeyPatch, tool_name: str) -> None:
    import sounio_mcp.server as server_module

    async def fake_tool(*args: object) -> dict[str, object]:
        return {"status": "runtime_error"}

    if tool_name == "sounio_run":
        monkeypatch.setattr(server_module, "run_tool", fake_tool)
    else:
        monkeypatch.setattr(server_module, "compile_tool", fake_tool)
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 16,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": tool_name,
                    "arguments": {"source_path": "fake.sio"},
                },
            }
        )
    )
    assert response is not None
    assert response["result"]["isError"] is True


@pytest.mark.parametrize(
    ("tool_name", "arguments", "schema_key", "expected_is_error"),
    [
        ("sounio_run", {"source_path": "examples/hello.sio"}, "sounio_run", False),
        (
            "sounio_compile",
            {"source_path": "examples/hello.sio", "target": "amiga"},
            "sounio_compile",
            True,
        ),
        ("sounio_test", {"test_pattern": "examples/hello.sio"}, "sounio_test", False),
    ],
)
def test_output_schemas_match_live_tool_results(
    tool_name: str,
    arguments: dict[str, object],
    schema_key: str,
    expected_is_error: bool,
) -> None:
    schemas = {tool["name"]: tool["outputSchema"] for tool in _tool_descriptors()}
    response = _dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 17,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": tool_name,
                    "arguments": arguments,
                },
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["isError"] is expected_is_error
    Draft202012Validator(schemas[schema_key]).validate(result["structuredContent"])
