"""FastMCP server exposing the checked Sounio compiler over local stdio."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import __version__
from .check import sounio_check as check_tool
from .compile import sounio_compile as compile_tool
from .errors_catalog import get_error_doc as error_resource
from .run import sounio_run as run_tool
from .stdlib_docs import get_stdlib_doc as stdlib_resource
from .test import sounio_test as test_tool

MODERN_PROTOCOL_VERSION = "2026-07-28"
LEGACY_PROTOCOL_VERSION = "2025-11-25"
SUPPORTED_PROTOCOL_VERSIONS = [MODERN_PROTOCOL_VERSION, LEGACY_PROTOCOL_VERSION]
META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
UNSUPPORTED_PROTOCOL_VERSION = -32022
SERVER_INSTRUCTIONS = (
    "Use sounio_check, sounio_compile, sounio_run, and sounio_test for local Sounio compiler loops."
)


class InvalidParamsError(ValueError):
    """A request violates the method-specific MCP parameter contract."""


class ToolInputError(ValueError):
    """A tool's own inputSchema rejected the supplied arguments.

    This is a recoverable tool-level failure, not a JSON-RPC protocol error:
    the outer ``tools/call`` request was well formed and named a real tool.
    """


class MethodNotFoundError(ValueError):
    """The request asked for a method this server does not implement."""


class UnsupportedProtocolVersionError(ValueError):
    """The request asked for a protocol revision this server does not support."""

    def __init__(self, requested: str) -> None:
        super().__init__(f"Unsupported protocol version: {requested}")
        self.requested = requested

    def response(self, request_id: object) -> dict[str, Any]:
        return _error_response(
            request_id,
            UNSUPPORTED_PROTOCOL_VERSION,
            "Unsupported protocol version",
            {
                "supported": SUPPORTED_PROTOCOL_VERSIONS,
                "requested": self.requested,
            },
        )


def _make_server() -> FastMCP:
    try:
        return FastMCP(
            name="sounio-compiler",
            instructions=(
                "Local-only Sounio compiler server. Use tools to check, compile, run, "
                "and test .sio files inside the workspace; use resources for stdlib "
                "and compiler error context."
            ),
            json_response=True,
        )
    except TypeError:
        return FastMCP("sounio-compiler")


mcp = _make_server()


@mcp.tool()
async def sounio_compile(
    source_path: str,
    target: str = "elf",
    optimization: str = "default",
) -> dict[str, Any]:
    """Compile a `.sio` source file.

    Example:
        `sounio_compile(source_path="examples/hello.sio", target="elf")`
    """

    return await compile_tool(source_path, target, optimization)


@mcp.tool()
async def sounio_check(source_path: str) -> dict[str, Any]:
    """Type-check a `.sio` source file and return structured diagnostics.

    Example:
        `sounio_check(source_path="tests/fixtures/broken_dose.sio")`
    """

    return await check_tool(source_path)


@mcp.tool()
async def sounio_run(
    source_path: str,
    args: list[str] | None = None,
    timeout_sec: int = 30,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Compile and run a `.sio` source file, capturing stdout/stderr/exit code.

    Example:
        `sounio_run(source_path="examples/hello.sio", args=[])`
    """

    return await run_tool(source_path, args, timeout_sec, env)


@mcp.tool()
async def sounio_test(
    test_pattern: str = "tests/run-pass",
    test_filter: str | None = None,
) -> dict[str, Any]:
    """Run Sounio tests and return per-test failures.

    Example:
        `sounio_test(test_pattern="tests/fixtures/broken", test_filter="*.sio")`
    """

    return await test_tool(test_pattern, test_filter)


@mcp.resource("sounio://stdlib/{module}")
async def get_stdlib_doc(module: str) -> str:
    """Return Markdown documentation for a Sounio standard-library module."""

    return stdlib_resource(module)


@mcp.resource("sounio://errors/{error_code}")
async def get_error_doc(error_code: str) -> str:
    """Return an explanation, examples, and fix suggestions for a compiler error code."""

    return error_resource(error_code)


def main() -> None:
    """Run the Sounio MCP server."""

    parser = argparse.ArgumentParser(description="Sounio compiler MCP server")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio"],
        help="MCP transport. v1 is local-only and supports stdio only.",
    )
    parser.add_argument("--version", action="version", version=f"sounio-mcp-server {__version__}")
    args = parser.parse_args()
    if args.transport == "stdio":
        _run_jsonrpc_stdio()
    else:  # pragma: no cover - argparse prevents this in v1.
        mcp.run(transport=args.transport)


def _run_jsonrpc_stdio() -> None:
    """Run a line-delimited MCP-compatible JSON-RPC stdio loop."""

    for line in sys.stdin:
        if not line.strip():
            continue
        response = _dispatch_jsonrpc_line(line)
        if response is not None:
            print(json.dumps(response, separators=(",", ":")), flush=True)


def _dispatch_jsonrpc_line(line: str) -> dict[str, Any] | None:
    try:
        request = json.loads(line)
    except json.JSONDecodeError as exc:
        return _error_response(None, -32700, f"parse error: {exc.msg}")
    if not isinstance(request, dict):
        return _error_response(None, -32600, "request must be a JSON object")
    legacy_one_shot = "jsonrpc" not in request
    request_id = request.get("id", 1 if legacy_one_shot else None)
    method = request.get("method")
    if not isinstance(method, str):
        return _error_response(request_id, -32600, "missing JSON-RPC method")
    if request_id is None:
        return None
    try:
        result = _handle_method(method, request.get("params", {}))
    except MethodNotFoundError as exc:
        return _error_response(request_id, -32601, str(exc))
    except InvalidParamsError as exc:
        return _error_response(request_id, -32602, str(exc))
    except UnsupportedProtocolVersionError as exc:
        return exc.response(request_id)
    except Exception as exc:  # pragma: no cover - adversarial path.
        return _error_response(request_id, -32603, str(exc))
    if request_id is None:
        return None
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


_MODERN_META_KEYS = (META_PROTOCOL_VERSION, META_CLIENT_INFO, META_CLIENT_CAPABILITIES)


def _modern_protocol_version(params: object) -> str | None:
    """Validate modern request metadata, returning its supported version if present.

    Modern validation applies only when ``_meta`` carries modern protocol keys;
    legacy metadata such as a bare ``progressToken`` stays on the legacy path.
    The protocol version and client capabilities are required for modern
    requests; client identity is optional per the 2026-07-28 schema but must be
    an object with string ``name`` and ``version`` when supplied (the upstream
    ``Implementation`` schema requires both fields).
    """

    if not isinstance(params, dict) or "_meta" not in params:
        return None
    meta = params.get("_meta")
    if not isinstance(meta, dict):
        raise InvalidParamsError("_meta must be an object")
    if not any(key in meta for key in _MODERN_META_KEYS):
        return None
    version = meta.get(META_PROTOCOL_VERSION)
    if not isinstance(version, str):
        raise InvalidParamsError(f"_meta.{META_PROTOCOL_VERSION} must be a string")
    if META_CLIENT_INFO in meta:
        client_info = meta[META_CLIENT_INFO]
        if not isinstance(client_info, dict):
            raise InvalidParamsError(f"_meta.{META_CLIENT_INFO} must be an object when supplied")
        for field in ("name", "version"):
            if not isinstance(client_info.get(field), str):
                raise InvalidParamsError(f"_meta.{META_CLIENT_INFO}.{field} must be a string")
    if not isinstance(meta.get(META_CLIENT_CAPABILITIES), dict):
        raise InvalidParamsError(f"_meta.{META_CLIENT_CAPABILITIES} must be an object")
    if version != MODERN_PROTOCOL_VERSION:
        raise UnsupportedProtocolVersionError(version)
    return version


def _discover_result() -> dict[str, Any]:
    return {
        "resultType": "complete",
        "supportedVersions": SUPPORTED_PROTOCOL_VERSIONS,
        "capabilities": {
            "tools": {"listChanged": False},
            "resources": {"subscribe": False, "listChanged": False},
        },
        "_meta": {
            META_SERVER_INFO: {"name": "sounio-compiler", "version": __version__},
        },
        "instructions": SERVER_INSTRUCTIONS,
        "ttlMs": 3_600_000,
        "cacheScope": "public",
    }


def _complete_modern_result(result: dict[str, Any], *, cache_scope: str) -> dict[str, Any]:
    """Mark a modern result complete and attach the 2026-07-28 cache contract.

    ``ttlMs=0`` makes no freshness promise. Static listings are public;
    resource contents read on a client's behalf stay private. Legacy results
    are returned unchanged by the callers.
    """

    result["resultType"] = "complete"
    result["ttlMs"] = 0
    result["cacheScope"] = cache_scope
    return result


def _handle_method(method: str, params: object) -> dict[str, Any]:
    if method == "initialize":
        return {
            "protocolVersion": LEGACY_PROTOCOL_VERSION,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"subscribe": False, "listChanged": False},
            },
            "serverInfo": {"name": "sounio-compiler", "version": __version__},
            "instructions": SERVER_INSTRUCTIONS,
        }
    modern = _modern_protocol_version(params)
    if method == "server/discover":
        if modern is None:
            raise InvalidParamsError("server/discover requires modern request _meta")
        return _discover_result()
    if method == "ping":
        return {"resultType": "complete"} if modern is not None else {}
    if method == "tools/list":
        result: dict[str, Any] = {"tools": _tool_descriptors()}
        if modern is not None:
            return _complete_modern_result(result, cache_scope="public")
        return result
    if method == "tools/call":
        return _call_tool(params, modern is not None)
    if method == "resources/list":
        result = {"resources": []}
        if modern is not None:
            return _complete_modern_result(result, cache_scope="public")
        return result
    if method in {"resources/templates/list", "resources/list_templates"}:
        result = {
            "resourceTemplates": [
                {
                    "uriTemplate": "sounio://stdlib/{module}",
                    "name": "sounio_stdlib",
                    "description": "Sounio standard-library documentation",
                    "mimeType": "text/markdown",
                },
                {
                    "uriTemplate": "sounio://errors/{error_code}",
                    "name": "sounio_errors",
                    "description": "Sounio compiler error catalogue",
                    "mimeType": "text/markdown",
                },
            ]
        }
        if modern is not None:
            return _complete_modern_result(result, cache_scope="public")
        return result
    if method == "resources/read":
        return _read_resource(params, modern is not None)
    raise MethodNotFoundError(f"unknown method: {method}")


def _error_response(
    request_id: object,
    code: int,
    message: str,
    data: object | None = None,
) -> dict[str, Any]:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": request_id, "error": error}


_JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
_DIAGNOSTIC_RECORD_SCHEMA = {
    "type": "object",
    "required": [
        "severity",
        "code",
        "message",
        "line",
        "column",
        "span",
        "related",
        "source",
        "range",
        "lsp_severity",
        "confidence",
    ],
    "additionalProperties": False,
    "properties": {
        "severity": {"enum": ["error", "warning", "info", "hint"]},
        "code": {"type": "string"},
        "message": {"type": "string"},
        "line": {"type": "integer", "minimum": 1},
        "column": {"type": "integer", "minimum": 1},
        "span": {"type": "object"},
        "related": {"type": "array"},
        "source": {"type": "string"},
        "range": {"type": "object"},
        "lsp_severity": {"type": ["integer", "string"]},
        "confidence": {"type": ["integer", "null"]},
    },
}
_CHECK_OUTPUT_SCHEMA = {
    "$schema": _JSON_SCHEMA_DIALECT,
    "type": "object",
    "required": [
        "valid",
        "diagnostics",
        "diagnostic_schema",
        "diagnostic_envelope",
        "duration_ms",
        "stdout",
        "stderr",
        "returncode",
        "schema",
    ],
    "additionalProperties": False,
    "properties": {
        "valid": {"type": "boolean"},
        "diagnostics": {"type": "array", "items": _DIAGNOSTIC_RECORD_SCHEMA},
        "diagnostic_schema": {"const": "sounio.diagnostic.v1"},
        "diagnostic_envelope": {"type": "object"},
        "duration_ms": {"type": "integer", "minimum": 0},
        "stdout": {"type": "string"},
        "stderr": {"type": "string"},
        "returncode": {"type": ["integer", "null"]},
        "schema": {"const": "sounio.mcp.check.v1"},
    },
}
_COMPILE_OUTPUT_SCHEMA = {
    "$schema": _JSON_SCHEMA_DIALECT,
    "type": "object",
    "required": [
        "status",
        "output_path",
        "stdout",
        "stderr",
        "diagnostics",
        "duration_ms",
        "warnings",
    ],
    "additionalProperties": False,
    "properties": {
        "status": {"enum": ["ok", "error"]},
        "output_path": {"type": ["string", "null"]},
        "stdout": {"type": "string"},
        "stderr": {"type": "string"},
        "diagnostics": {"type": "array", "items": _DIAGNOSTIC_RECORD_SCHEMA},
        "duration_ms": {"type": "integer", "minimum": 0},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "returncode": {"type": ["integer", "null"]},
    },
}
_RUN_OUTPUT_SCHEMA = {
    "$schema": _JSON_SCHEMA_DIALECT,
    "type": "object",
    "required": ["status", "stdout", "stderr", "exit_code", "duration_ms", "diagnostics"],
    "additionalProperties": False,
    "properties": {
        "status": {"enum": ["ok", "compile_error", "runtime_error", "timeout"]},
        "stdout": {"type": "string"},
        "stderr": {"type": "string"},
        "exit_code": {"type": ["integer", "null"]},
        "duration_ms": {"type": "integer", "minimum": 0},
        "diagnostics": {"type": "array", "items": _DIAGNOSTIC_RECORD_SCHEMA},
    },
}
_TEST_FAILURE_SCHEMA = {
    "type": "object",
    "required": ["name", "stdout", "stderr", "expected", "got"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string"},
        "stdout": {"type": "string"},
        "stderr": {"type": "string"},
        "expected": {"type": "string"},
        "got": {"type": "string"},
    },
}
_TEST_OUTPUT_SCHEMA = {
    "$schema": _JSON_SCHEMA_DIALECT,
    "type": "object",
    "required": ["total", "passed", "failed", "skipped", "duration_sec", "failures"],
    "additionalProperties": False,
    "properties": {
        "total": {"type": "integer", "minimum": 0},
        "passed": {"type": "integer", "minimum": 0},
        "failed": {"type": "integer", "minimum": 0},
        "skipped": {"type": "integer", "minimum": 0},
        "duration_sec": {"type": "number", "minimum": 0},
        "failures": {"type": "array", "items": _TEST_FAILURE_SCHEMA},
    },
}


def _tool_descriptors() -> list[dict[str, Any]]:
    return [
        {
            "name": "sounio_compile",
            "description": "Compile a Sounio source file (.sio) to a local target artefact.",
            "inputSchema": {
                "$schema": _JSON_SCHEMA_DIALECT,
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "target": {"type": "string", "default": "elf"},
                    "optimization": {"type": "string", "default": "default"},
                },
                "required": ["source_path"],
            },
            "outputSchema": _COMPILE_OUTPUT_SCHEMA,
        },
        {
            "name": "sounio_check",
            "description": "Type-check a Sounio source file and return structured diagnostics.",
            "inputSchema": {
                "$schema": _JSON_SCHEMA_DIALECT,
                "type": "object",
                "properties": {"source_path": {"type": "string"}},
                "required": ["source_path"],
            },
            "outputSchema": _CHECK_OUTPUT_SCHEMA,
        },
        {
            "name": "sounio_run",
            "description": "Compile and run a Sounio source file.",
            "inputSchema": {
                "$schema": _JSON_SCHEMA_DIALECT,
                "type": "object",
                "properties": {
                    "source_path": {"type": "string"},
                    "args": {"type": "array", "items": {"type": "string"}},
                    "timeout_sec": {"type": "integer", "default": 30},
                    "env": {"type": "object", "additionalProperties": {"type": "string"}},
                },
                "required": ["source_path"],
            },
            "outputSchema": _RUN_OUTPUT_SCHEMA,
        },
        {
            "name": "sounio_test",
            "description": "Run Sounio tests and return aggregate/per-test status.",
            "inputSchema": {
                "$schema": _JSON_SCHEMA_DIALECT,
                "type": "object",
                "properties": {
                    "test_pattern": {"type": "string", "default": "tests/run-pass"},
                    "test_filter": {"type": "string"},
                },
            },
            "outputSchema": _TEST_OUTPUT_SCHEMA,
        },
    ]


_TOOL_ARGUMENT_SPEC: dict[str, dict[str, frozenset[str]]] = {
    "sounio_compile": {
        "required": frozenset({"source_path"}),
        "strings": frozenset({"source_path", "target", "optimization"}),
        "string_lists": frozenset(),
        "integers": frozenset(),
        "string_maps": frozenset(),
    },
    "sounio_check": {
        "required": frozenset({"source_path"}),
        "strings": frozenset({"source_path"}),
        "string_lists": frozenset(),
        "integers": frozenset(),
        "string_maps": frozenset(),
    },
    "sounio_run": {
        "required": frozenset({"source_path"}),
        "strings": frozenset({"source_path"}),
        "string_lists": frozenset({"args"}),
        "integers": frozenset({"timeout_sec"}),
        "string_maps": frozenset({"env"}),
    },
    "sounio_test": {
        "required": frozenset(),
        "strings": frozenset({"test_pattern", "test_filter"}),
        "string_lists": frozenset(),
        "integers": frozenset(),
        "string_maps": frozenset(),
    },
}


def _validate_tool_arguments(name: str, arguments: dict[str, Any]) -> None:
    """Enforce the advertised inputSchema types before invoking a tool.

    Applies to both protocol eras: the advertised schemas are era-independent,
    so a schema-validating client and a direct wire client must observe the
    same acceptance decision for the same invocation. Omitted optional keys
    keep their defaults; an explicit JSON null is not an omission and is
    rejected for every non-nullable typed argument.
    """

    spec = _TOOL_ARGUMENT_SPEC[name]
    for key in sorted(spec["required"]):
        if key not in arguments:
            raise ToolInputError(f"tools/call arguments.{key} is required for {name}")
    for key in sorted(spec["strings"]):
        if key in arguments and not isinstance(arguments[key], str):
            raise ToolInputError(f"tools/call arguments.{key} must be a string")
    for key in sorted(spec["string_lists"]):
        if key not in arguments:
            continue
        value = arguments[key]
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ToolInputError(f"tools/call arguments.{key} must be an array of strings")
    for key in sorted(spec["integers"]):
        if key not in arguments:
            continue
        value = arguments[key]
        if isinstance(value, bool):
            raise ToolInputError(f"tools/call arguments.{key} must be an integer")
        if isinstance(value, float):
            # JSON Schema 2020-12 considers numbers without a fractional part
            # integers, so 45.0 is accepted; the caller normalizes it to int.
            if value.is_integer():
                continue
            raise ToolInputError(f"tools/call arguments.{key} must be an integer")
        if not isinstance(value, int):
            raise ToolInputError(f"tools/call arguments.{key} must be an integer")
    for key in sorted(spec["string_maps"]):
        if key not in arguments:
            continue
        value = arguments[key]
        if not isinstance(value, dict) or not all(
            isinstance(map_key, str) and isinstance(map_value, str)
            for map_key, map_value in value.items()
        ):
            raise ToolInputError(f"tools/call arguments.{key} must be an object of strings")


def _call_tool(params: object, modern: bool) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise InvalidParamsError("tools/call params must be an object")
    name = params.get("name")
    arguments = params.get("arguments", {})
    if not isinstance(name, str):
        raise InvalidParamsError("tools/call params.name must be a string")
    if not isinstance(arguments, dict):
        raise InvalidParamsError("tools/call params.arguments must be an object")
    if name not in _TOOL_ARGUMENT_SPEC:
        raise InvalidParamsError(f"unknown tool: {name}")
    try:
        _validate_tool_arguments(name, arguments)
    except ToolInputError as exc:
        # A valid outer tools/call whose arguments violate the advertised
        # inputSchema is a recoverable tool error, not a JSON-RPC protocol
        # error (both the 2025-11-25 and 2026-07-28 error-handling contracts
        # reserve -32602 for the protocol layer). Return isError=true with
        # the diagnostic and no tool invocation so the client can repair and
        # retry. structuredContent is omitted: there is no result document to
        # validate against the advertised outputSchema on this path. Outer
        # request problems (bad params container, non-string name, unknown
        # tool) keep -32602 above and in the dispatch table.
        response = {
            "content": [{"type": "text", "text": str(exc)}],
            "isError": True,
        }
        if modern:
            response["resultType"] = "complete"
        return response

    if name == "sounio_compile":
        result = asyncio.run(
            compile_tool(
                str(arguments.get("source_path", "")),
                str(arguments.get("target", "elf")),
                str(arguments.get("optimization", "default")),
            )
        )
    elif name == "sounio_check":
        result = asyncio.run(check_tool(str(arguments.get("source_path", ""))))
    elif name == "sounio_run":
        raw_args = arguments.get("args")
        run_args = [str(item) for item in raw_args] if isinstance(raw_args, list) else None
        raw_env = arguments.get("env")
        run_env = (
            {str(key): str(value) for key, value in raw_env.items()}
            if isinstance(raw_env, dict)
            else None
        )
        timeout = arguments.get("timeout_sec", 30)
        result = asyncio.run(
            run_tool(
                str(arguments.get("source_path", "")),
                run_args,
                int(timeout) if isinstance(timeout, (int, float)) else 30,
                run_env,
            )
        )
    elif name == "sounio_test":
        raw_filter = arguments.get("test_filter")
        result = asyncio.run(
            test_tool(
                str(arguments.get("test_pattern", "tests/run-pass")),
                str(raw_filter) if raw_filter is not None else None,
            )
        )
    else:
        raise InvalidParamsError(f"unknown tool: {name}")
    is_error = False
    if name in {"sounio_run", "sounio_compile"}:
        is_error = result.get("status") != "ok"
    response = {
        "content": [{"type": "text", "text": json.dumps(result)}],
        "structuredContent": result,
        "isError": is_error,
    }
    if modern:
        response["resultType"] = "complete"
    return response


def _read_resource(params: object, modern: bool) -> dict[str, Any]:
    if not isinstance(params, dict):
        raise InvalidParamsError("resources/read params must be an object")
    uri = params.get("uri")
    if not isinstance(uri, str):
        raise InvalidParamsError("resources/read params.uri must be a string")
    if uri.startswith("sounio://stdlib/"):
        text = stdlib_resource(uri.removeprefix("sounio://stdlib/"))
    elif uri.startswith("sounio://errors/"):
        text = error_resource(uri.removeprefix("sounio://errors/"))
    else:
        raise InvalidParamsError(f"unknown resource URI: {uri}")
    result: dict[str, Any] = {"contents": [{"uri": uri, "mimeType": "text/markdown", "text": text}]}
    if modern:
        return _complete_modern_result(result, cache_scope="private")
    return result


if __name__ == "__main__":
    main()
