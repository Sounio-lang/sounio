from __future__ import annotations

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import sounio_mcp.check as check_module
import sounio_mcp.compile as compile_module
from sounio_mcp.errors_catalog import ERROR_CATALOG, get_error_doc
from sounio_mcp.run import sounio_run
from sounio_mcp.stdlib_docs import get_stdlib_doc
from sounio_mcp.test import sounio_test


@pytest.mark.asyncio
async def test_sounio_check_resolution_failure_matches_output_schema() -> None:
    from sounio_mcp.server import _tool_descriptors

    result = await check_module.sounio_check("not-a-source.txt")
    schemas = {tool["name"]: tool["outputSchema"] for tool in _tool_descriptors()}
    Draft202012Validator(schemas["sounio_check"]).validate(result)
    assert result["valid"] is False
    assert result["returncode"] is None
    assert result["diagnostics"][0]["severity"] == "error"


@pytest.mark.asyncio
async def test_sounio_check_reports_broken_fixture() -> None:
    result = await check_module.sounio_check("tests/fixtures/broken_dose.sio")
    assert result["valid"] is False
    assert result["diagnostics"]
    assert result["diagnostic_schema"] == "sounio.diagnostic.v1"


@pytest.mark.asyncio
async def test_sounio_check_shared_schema_envelope_validates() -> None:
    from sounio_mcp.common import REPO_ROOT

    result = await check_module.sounio_check("tests/fixtures/broken_dose.sio")
    schema_path = REPO_ROOT / "tools" / "shared" / "diagnostic_schema.json"
    with open(schema_path, encoding="utf-8") as handle:
        schema = json.load(handle)
    Draft202012Validator(schema).validate(result["diagnostic_envelope"])


def test_check_validity_treats_warnings_as_non_fatal() -> None:
    assert check_module.has_error_diagnostics([]) is False
    assert check_module.has_error_diagnostics([{"severity": "warning", "lsp_severity": 2}]) is False
    assert check_module.has_error_diagnostics([{"severity": "info"}, {"severity": "hint"}]) is False
    assert (
        check_module.has_error_diagnostics([{"severity": "warning"}, {"severity": "error"}]) is True
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stderr", "returncode", "timed_out", "expected_valid", "expected_severity"),
    [
        ("warning[E-SRB-000]: advisory", 0, False, True, "warning"),
        ("error[E001]: invalid warning_count", 0, False, False, "error"),
        ("warning[E-SRB-000]: advisory", 1, False, False, "warning"),
        ("warning[E-SRB-000]: advisory", 0, True, False, "warning"),
    ],
)
async def test_sounio_check_validity_uses_diagnostic_severity(
    monkeypatch: pytest.MonkeyPatch,
    stderr: str,
    returncode: int,
    timed_out: bool,
    expected_valid: bool,
    expected_severity: str,
) -> None:
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.setattr(check_module, "sio_source_path", lambda _value: Path("/tmp/fake.sio"))
    monkeypatch.setattr(check_module, "resolve_souc", lambda: Path("/bin/souc"))

    async def fake_run_command(*args: object, **kwargs: object) -> object:
        return SimpleNamespace(
            args=(),
            returncode=returncode,
            stdout="",
            stderr=stderr,
            duration_ms=1,
            timed_out=timed_out,
        )

    monkeypatch.setattr(check_module, "run_command", fake_run_command)
    result = await check_module.sounio_check("fake.sio")
    assert result["valid"] is expected_valid
    assert result["diagnostics"][0]["severity"] == expected_severity


@pytest.mark.asyncio
async def test_sounio_check_hello_is_valid_despite_advisory_warnings() -> None:
    result = await check_module.sounio_check("tools/mcp/tests/fixtures/mcp_hello.sio")
    assert result["valid"] is True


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
    result = await compile_module.sounio_compile("examples/hello.sio", target="amiga")
    assert result["status"] == "error"
    assert "unsupported target" in result["stderr"]


@pytest.mark.asyncio
async def test_sounio_compile_nonzero_exit_with_artifact_is_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    result = await compile_module.sounio_compile("examples/hello.sio")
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
