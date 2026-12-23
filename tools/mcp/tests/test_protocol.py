from __future__ import annotations

import json
import os
import sys
from datetime import timedelta

import pytest
from jsonschema import Draft202012Validator
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

import sounio_mcp.server as server_module


def test_one_shot_jsonrpc_returns_structured_content() -> None:
    response = server_module._dispatch_jsonrpc_line(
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
    response = server_module._dispatch_jsonrpc_line(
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
    response = server_module._dispatch_jsonrpc_line(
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
    response = server_module._dispatch_jsonrpc_line(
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


def test_modern_request_requires_client_capabilities() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientInfo": {
                            "name": "protocol-test",
                            "version": "1.0",
                        },
                    }
                },
            }
        )
    )
    assert response is not None
    assert response["error"]["code"] == -32602


def test_modern_tools_list_and_call_include_result_type_and_schemas() -> None:
    response = server_module._dispatch_jsonrpc_line(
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

    call = server_module._dispatch_jsonrpc_line(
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
    response = server_module._dispatch_jsonrpc_line(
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
    async def fake_tool(*args: object) -> dict[str, object]:
        return {"status": "runtime_error"}

    if tool_name == "sounio_run":
        monkeypatch.setattr(server_module, "run_tool", fake_tool)
    else:
        monkeypatch.setattr(server_module, "compile_tool", fake_tool)
    response = server_module._dispatch_jsonrpc_line(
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
    schemas = {tool["name"]: tool["outputSchema"] for tool in server_module._tool_descriptors()}
    response = server_module._dispatch_jsonrpc_line(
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


def _modern_meta_without_client_info() -> dict[str, object]:
    return {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }


def test_modern_request_without_client_info_is_accepted() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 18,
                "method": "server/discover",
                "params": {"_meta": _modern_meta_without_client_info()},
            }
        )
    )
    assert response is not None
    assert response["result"]["resultType"] == "complete"
    assert response["result"]["supportedVersions"] == ["2026-07-28", "2025-11-25"]


def test_modern_client_info_must_be_object_when_supplied() -> None:
    meta = _modern_meta_without_client_info()
    meta["io.modelcontextprotocol/clientInfo"] = "not-an-object"
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 19,
                "method": "server/discover",
                "params": {"_meta": meta},
            }
        )
    )
    assert response is not None
    assert response["error"]["code"] == -32602


def test_legacy_progress_token_metadata_stays_on_legacy_path() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/list",
                "params": {"_meta": {"progressToken": "tok-1"}},
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert "resultType" not in result
    assert {tool["name"] for tool in result["tools"]} == {
        "sounio_compile",
        "sounio_check",
        "sounio_run",
        "sounio_test",
    }


def test_modern_ping_includes_result_type() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "ping",
                "params": {"_meta": _modern_meta()},
            }
        )
    )
    assert response is not None
    assert response["result"] == {"resultType": "complete"}


def test_legacy_ping_returns_empty_result() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps({"jsonrpc": "2.0", "id": 22, "method": "ping"})
    )
    assert response is not None
    assert response["result"] == {}


def test_unknown_method_is_method_not_found() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 23,
                "method": "sounio/unknown",
                "params": {"_meta": _modern_meta()},
            }
        )
    )
    assert response is not None
    assert response["error"]["code"] == -32601


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"source_path": 42},
        {"source_path": "examples/hello.sio", "args": "not-an-array"},
        {"source_path": "examples/hello.sio", "args": ["ok", 7]},
        {"source_path": "examples/hello.sio", "timeout_sec": "bad"},
        {"source_path": "examples/hello.sio", "timeout_sec": True},
        {"source_path": None},
        {"source_path": "examples/hello.sio", "args": None},
        {"source_path": "examples/hello.sio", "timeout_sec": None},
        {"source_path": "examples/hello.sio", "timeout_sec": 45.5},
        {"source_path": "examples/hello.sio", "env": None},
        {"source_path": "examples/hello.sio", "env": "bad"},
        {"source_path": "examples/hello.sio", "env": {"KEY": 1}},
    ],
)
def test_invalid_run_arguments_return_tool_error_without_invocation(
    monkeypatch: pytest.MonkeyPatch, arguments: dict[str, object]
) -> None:
    # P1: a valid outer tools/call whose arguments violate the advertised
    # inputSchema is a recoverable tool error (isError=true), not a JSON-RPC
    # -32602 protocol error. No tool is invoked, and no structuredContent is
    # emitted on this path (there is no output-schema-shaped result document).
    invoked: list[object] = []

    async def fake_run(*args: object) -> dict[str, object]:
        invoked.append(args)
        return {"status": "ok"}

    monkeypatch.setattr(server_module, "run_tool", fake_run)
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 24,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": "sounio_run",
                    "arguments": arguments,
                },
            }
        )
    )
    assert response is not None
    assert "error" not in response
    result = response["result"]
    assert result["isError"] is True
    assert result["resultType"] == "complete"
    assert "structuredContent" not in result
    assert result["content"][0]["type"] == "text"
    assert "tools/call arguments." in result["content"][0]["text"]
    assert invoked == []


def test_invalid_arguments_return_tool_error_on_legacy_path_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Same inner/outer distinction on the legacy path: isError=true with no
    # resultType and no structuredContent; the tool is never invoked.
    invoked: list[object] = []

    async def fake_run(*args: object) -> dict[str, object]:
        invoked.append(args)
        return {"status": "ok"}

    monkeypatch.setattr(server_module, "run_tool", fake_run)
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 25,
                "method": "tools/call",
                "params": {
                    "name": "sounio_run",
                    "arguments": {"source_path": "examples/hello.sio", "args": "bad"},
                },
            }
        )
    )
    assert response is not None
    assert "error" not in response
    result = response["result"]
    assert result["isError"] is True
    assert "resultType" not in result
    assert "structuredContent" not in result
    assert "tools/call arguments." in result["content"][0]["text"]
    assert invoked == []


def test_check_input_schema_violations_are_tool_errors_in_both_eras(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P1 acceptance: known sounio_check with {} or numeric source_path yields
    # isError=true with the diagnostic and no invocation, modern and legacy.
    invoked: list[object] = []

    async def fake_check(*args: object) -> dict[str, object]:
        invoked.append(args)
        return {"status": "ok"}

    monkeypatch.setattr(server_module, "check_tool", fake_check)
    for request_id, arguments, modern in [
        (26, {}, True),
        (27, {"source_path": 42}, True),
        (28, {}, False),
        (29, {"source_path": 42}, False),
    ]:
        params: dict[str, object] = {"name": "sounio_check", "arguments": arguments}
        if modern:
            params["_meta"] = _modern_meta()
        response = server_module._dispatch_jsonrpc_line(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "tools/call",
                    "params": params,
                }
            )
        )
        assert response is not None
        assert "error" not in response
        result = response["result"]
        assert result["isError"] is True
        assert "structuredContent" not in result
        if modern:
            assert result["resultType"] == "complete"
        else:
            assert "resultType" not in result
        assert "source_path" in result["content"][0]["text"]
    assert invoked == []


def test_outer_tools_call_errors_stay_jsonrpc_protocol_errors() -> None:
    # Outer request problems keep -32602: a non-object arguments container and
    # an unknown tool name are protocol errors, not recoverable tool errors.
    for request_id, params in [
        (30, {"name": "sounio_check", "arguments": "not-an-object"}),
        (31, {"name": "sounio_no_such_tool", "arguments": {}}),
    ]:
        response = server_module._dispatch_jsonrpc_line(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "tools/call",
                    "params": params,
                }
            )
        )
        assert response is not None
        assert response["error"]["code"] == -32602


def test_omitted_optional_arguments_keep_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invoked: list[object] = []

    async def fake_run(*args: object) -> dict[str, object]:
        invoked.append(args)
        return {"status": "ok"}

    monkeypatch.setattr(server_module, "run_tool", fake_run)
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 26,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": "sounio_run",
                    "arguments": {"source_path": "examples/hello.sio"},
                },
            }
        )
    )
    assert response is not None
    assert response["result"]["isError"] is False
    assert invoked == [("examples/hello.sio", None, 30, None)]


def test_check_resolution_error_matches_output_schema() -> None:
    schemas = {tool["name"]: tool["outputSchema"] for tool in server_module._tool_descriptors()}
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 27,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": "sounio_check",
                    "arguments": {"source_path": "does/not/exist.sio"},
                },
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["structuredContent"]["valid"] is False
    assert result["structuredContent"]["returncode"] is None
    Draft202012Validator(schemas["sounio_check"]).validate(result["structuredContent"])


def test_modern_client_info_null_is_rejected() -> None:
    meta = _modern_meta_without_client_info()
    meta["io.modelcontextprotocol/clientInfo"] = None
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 28,
                "method": "server/discover",
                "params": {"_meta": meta},
            }
        )
    )
    assert response is not None
    assert response["error"]["code"] == -32602


def test_modern_client_info_requires_string_name_and_version() -> None:
    # The 2026-07-28 Implementation schema requires string name and version
    # whenever clientInfo is supplied; omission of the whole object stays
    # optional (covered by test_modern_request_without_client_info_is_accepted).
    invalid_identities: list[object] = [
        {},  # both fields missing
        {"name": "protocol-test"},  # version missing
        {"version": "1.0"},  # name missing
        {"name": 42, "version": "1.0"},  # wrong type
        {"name": "protocol-test", "version": None},  # null is not omitted
    ]
    for index, identity in enumerate(invalid_identities):
        meta = _modern_meta_without_client_info()
        meta["io.modelcontextprotocol/clientInfo"] = identity
        response = server_module._dispatch_jsonrpc_line(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 100 + index,
                    "method": "server/discover",
                    "params": {"_meta": meta},
                }
            )
        )
        assert response is not None
        assert response["error"]["code"] == -32602


def test_modern_client_info_valid_object_is_accepted() -> None:
    meta = _modern_meta_without_client_info()
    # Optional Implementation fields (title, description, ...) stay allowed.
    meta["io.modelcontextprotocol/clientInfo"] = {
        "name": "protocol-test",
        "version": "1.0",
        "title": "Protocol Test Client",
    }
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 110,
                "method": "server/discover",
                "params": {"_meta": meta},
            }
        )
    )
    assert response is not None
    assert response["result"]["resultType"] == "complete"


def test_modern_list_results_include_cache_metadata() -> None:
    for request_id, method in [
        (29, "tools/list"),
        (30, "resources/list"),
        (31, "resources/templates/list"),
    ]:
        response = server_module._dispatch_jsonrpc_line(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": method,
                    "params": {"_meta": _modern_meta()},
                }
            )
        )
        assert response is not None
        result = response["result"]
        assert result["resultType"] == "complete"
        assert result["ttlMs"] == 0
        assert result["cacheScope"] == "public"


def test_modern_resource_read_cache_metadata_is_private() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 32,
                "method": "resources/read",
                "params": {"_meta": _modern_meta(), "uri": "sounio://errors/E070"},
            }
        )
    )
    assert response is not None
    result = response["result"]
    assert result["resultType"] == "complete"
    assert result["ttlMs"] == 0
    assert result["cacheScope"] == "private"


def test_legacy_list_results_have_no_cache_metadata() -> None:
    response = server_module._dispatch_jsonrpc_line(
        json.dumps({"jsonrpc": "2.0", "id": 33, "method": "tools/list"})
    )
    assert response is not None
    result = response["result"]
    assert "resultType" not in result
    assert "ttlMs" not in result
    assert "cacheScope" not in result


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("sounio_check", {"source_path": None}),
        ("sounio_compile", {"source_path": None}),
        ("sounio_compile", {"source_path": "examples/hello.sio", "target": None}),
        ("sounio_run", {"source_path": "examples/hello.sio", "args": None}),
        ("sounio_run", {"source_path": "examples/hello.sio", "timeout_sec": None}),
        ("sounio_run", {"source_path": "examples/hello.sio", "env": None}),
        ("sounio_test", {"test_pattern": None}),
        ("sounio_test", {"test_filter": None}),
    ],
)
def test_present_null_arguments_rejected_for_every_tool(
    tool_name: str, arguments: dict[str, object]
) -> None:
    with pytest.raises(server_module.ToolInputError):
        server_module._validate_tool_arguments(tool_name, arguments)


def test_integral_float_timeout_is_accepted_and_normalized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    invoked: list[object] = []

    async def fake_run(*args: object) -> dict[str, object]:
        invoked.append(args)
        return {"status": "ok"}

    monkeypatch.setattr(server_module, "run_tool", fake_run)
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 34,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": "sounio_run",
                    "arguments": {"source_path": "examples/hello.sio", "timeout_sec": 45.0},
                },
            }
        )
    )
    assert response is not None
    assert response["result"]["isError"] is False
    assert invoked == [("examples/hello.sio", None, 45, None)]


def test_check_resolution_error_envelope_matches_shared_schema() -> None:
    from sounio_mcp.common import REPO_ROOT

    schema_path = REPO_ROOT / "tools" / "shared" / "diagnostic_schema.json"
    with open(schema_path, encoding="utf-8") as handle:
        schema = json.load(handle)
    response = server_module._dispatch_jsonrpc_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 35,
                "method": "tools/call",
                "params": {
                    "_meta": _modern_meta(),
                    "name": "sounio_check",
                    "arguments": {"source_path": "does/not/exist.sio"},
                },
            }
        )
    )
    assert response is not None
    envelope = response["result"]["structuredContent"]["diagnostic_envelope"]
    assert isinstance(envelope["uri"], str)
    assert envelope["uri"].startswith("file://")
    assert envelope["uri"].endswith("/does/not/exist.sio")
    assert envelope["diagnostics"][0]["severity"] == 1
    Draft202012Validator(schema).validate(envelope)
