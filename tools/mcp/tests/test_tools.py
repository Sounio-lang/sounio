from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from sounio_mcp.check import sounio_check
from sounio_mcp.compile import sounio_compile
from sounio_mcp.errors_catalog import ERROR_CATALOG, get_error_doc
from sounio_mcp.run import sounio_run
from sounio_mcp.stdlib_docs import get_stdlib_doc
from sounio_mcp.test import sounio_test


@pytest.mark.asyncio
async def test_sounio_check_reports_broken_fixture() -> None:
    result = await sounio_check("tests/fixtures/broken_dose.sio")
    assert result["valid"] is False
    assert result["diagnostics"]
    assert result["diagnostic_schema"] == "sounio.diagnostic.v1"


@pytest.mark.asyncio
async def test_sounio_check_shared_schema_envelope_validates() -> None:
    from sounio_mcp.common import REPO_ROOT

    result = await sounio_check("tests/fixtures/broken_dose.sio")
    schema_path = REPO_ROOT / "tools" / "shared" / "diagnostic_schema.json"
    with open(schema_path, encoding="utf-8") as handle:
        schema = json.load(handle)
    Draft202012Validator(schema).validate(result["diagnostic_envelope"])


@pytest.mark.asyncio
async def test_sounio_run_hello() -> None:
    result = await sounio_run("tools/mcp/tests/fixtures/mcp_hello.sio")
    assert result["status"] == "ok"
    assert "MCP_HELLO_OK" in result["stdout"]


@pytest.mark.asyncio
async def test_sounio_run_rejects_secret_env() -> None:
    result = await sounio_run("examples/hello.sio", env={"API_TOKEN": "nope"})
    assert result["status"] == "runtime_error"
    assert "sensitive environment key" in result["stderr"]


@pytest.mark.asyncio
async def test_sounio_compile_rejects_unknown_target() -> None:
    result = await sounio_compile("examples/hello.sio", target="amiga")
    assert result["status"] == "error"
    assert "unsupported target" in result["stderr"]


@pytest.mark.asyncio
async def test_sounio_compile_nonzero_exit_with_artifact_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sounio_mcp.compile as compile_module
    from sounio_mcp.common import CommandResult

    async def fake_check(source_path: str) -> dict[str, object]:
        return {
            "valid": True,
            "stdout": "",
            "stderr": "",
            "diagnostics": [],
            "duration_ms": 0,
        }

    async def fake_run_command(
        args: object, *, timeout_sec: int = 60, **kwargs: object
    ) -> CommandResult:
        argv = list(args)  # type: ignore[arg-type]
        output_path = Path(argv[argv.index("-o") + 1])
        output_path.write_bytes(b"partial-artifact")
        return CommandResult(
            args=tuple(str(arg) for arg in argv),
            returncode=1,
            stdout="",
            stderr="souc compile failed after writing a partial artefact",
            duration_ms=1,
        )

    monkeypatch.setattr(compile_module, "sounio_check", fake_check)
    monkeypatch.setattr(compile_module, "run_command", fake_run_command)
    result = await sounio_compile("examples/hello.sio")
    assert result["status"] == "error"
    assert result["output_path"] is None
    assert result["returncode"] == 1


@pytest.mark.asyncio
async def test_sounio_test_can_run_filtered_file() -> None:
    result = await sounio_test("examples/hello.sio")
    assert result["total"] == 1
    assert result["passed"] == 1
    assert result["failed"] == 0


def test_stdlib_resource_returns_markdown() -> None:
    doc = get_stdlib_doc("stats")
    assert "stats" in doc.lower()


def test_error_catalog_has_promoted_traceable_entries() -> None:
    assert len(ERROR_CATALOG) >= 20
    doc = get_error_doc("E070")
    assert "E070" in doc
    assert "Provenance" in doc
