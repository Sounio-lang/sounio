"""Implementation of the `sounio_check` MCP tool."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import REPO_ROOT, SounioToolError, resolve_souc, run_command, sio_source_path
from .diagnostics import (
    diagnostics_from_payload,
    shared_diagnostic_envelope,
    unresolved_diagnostic_envelope,
)


def has_error_diagnostics(diagnostics: list[dict[str, Any]]) -> bool:
    """Return True when a diagnostic list contains at least one error.

    Warning-severity diagnostics (for example the science-boundary reporter's
    advisory ``warning[E-SRB-000]`` lines) do not make a check invalid: the
    compiler's own verdict is the process exit status.
    """

    return any(d.get("severity") == "error" for d in diagnostics)


def has_error_diagnostics(diagnostics: list[dict[str, Any]]) -> bool:
    """Return True when a diagnostic list contains at least one error.

    Warning-severity diagnostics (for example the science-boundary reporter's
    advisory ``warning[E-SRB-000]`` lines) do not make a check invalid: the
    compiler's own verdict is the process exit status.
    """

    return any(d.get("severity") == "error" for d in diagnostics)


async def sounio_check(source_path: str) -> dict[str, Any]:
    """Type-check a Sounio source file and return structured diagnostics."""

    source: Path | None = None
    try:
        source = sio_source_path(source_path)
        souc = resolve_souc()
    except SounioToolError as exc:
        diagnostics = [
            {
                "severity": "error",
                "code": "E001",
                "message": str(exc),
                "line": 1,
                "column": 1,
                "span": {"start": [1, 1], "end": [1, 1]},
                "related": [],
                "source": "sounio:mcp",
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 0, "character": 0},
                },
                "lsp_severity": 1,
                "confidence": None,
            }
        ]
        return {
            "valid": False,
            "diagnostics": diagnostics,
            "diagnostic_schema": "sounio.diagnostic.v1",
            "diagnostic_envelope": (
                shared_diagnostic_envelope("", source, diagnostics)
                if source is not None
                else unresolved_diagnostic_envelope(source_path, REPO_ROOT, diagnostics)
            ),
            "duration_ms": 0,
            "stdout": "",
            "stderr": "",
            "returncode": None,
            "schema": "sounio.mcp.check.v1",
        }

    result = await run_command([souc, "check", source, "--json"], timeout_sec=30)
    diagnostics = diagnostics_from_payload(result.stdout, result.stderr)
    if result.timed_out and not diagnostics:
        diagnostics = [
            {
                "severity": "error",
                "code": "E001",
                "message": "souc check timed out",
                "line": 1,
                "column": 1,
                "span": {"start": [1, 1], "end": [1, 1]},
                "related": [],
                "source": "sounio:type",
                "range": {
                    "start": {"line": 0, "character": 0},
                    "end": {"line": 0, "character": 0},
                },
                "lsp_severity": 1,
                "confidence": None,
            }
        ]
    if result.returncode not in {0, None} and not diagnostics:
        diagnostics = diagnostics_from_payload("", result.stderr)
        if not diagnostics:
            diagnostics = [
                {
                    "severity": "error",
                    "code": "E001",
                    "message": f"souc check failed with exit code {result.returncode}",
                    "line": 1,
                    "column": 1,
                    "span": {"start": [1, 1], "end": [1, 1]},
                    "related": [],
                    "source": "sounio:type",
                    "range": {
                        "start": {"line": 0, "character": 0},
                        "end": {"line": 0, "character": 0},
                    },
                    "lsp_severity": 1,
                    "confidence": None,
                }
            ]
    return {
        "valid": (
            not has_error_diagnostics(diagnostics)
            and not result.timed_out
            and result.returncode == 0
        ),
        "diagnostics": diagnostics,
        "diagnostic_schema": "sounio.diagnostic.v1",
        "diagnostic_envelope": shared_diagnostic_envelope(result.stdout, source, diagnostics),
        "duration_ms": result.duration_ms,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
        "schema": "sounio.mcp.check.v1",
    }
