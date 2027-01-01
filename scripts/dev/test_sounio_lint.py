#!/usr/bin/env python3
"""Unit tests for scripts/dev/sounio-lint.py semicolon handling."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

LINT_PATH = Path(__file__).resolve().parent / "sounio-lint.py"
SPEC = importlib.util.spec_from_file_location("sounio_lint", LINT_PATH)
assert SPEC is not None and SPEC.loader is not None
sounio_lint = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = sounio_lint
SPEC.loader.exec_module(sounio_lint)


def assert_no_semi_errors(snippet: str) -> None:
    res = sounio_lint.lint(snippet, "<test>")
    semi = [d for d in res.errors if d.rule == "no_semicolons"]
    assert not semi, f"unexpected no_semicolons error on {snippet!r}: {semi}"


def assert_semi_error(snippet: str, expected_col: int) -> None:
    res = sounio_lint.lint(snippet, "<test>")
    semi = [d for d in res.errors if d.rule == "no_semicolons"]
    assert semi, f"expected no_semicolons error on {snippet!r}, got {res.errors}"
    assert semi[0].col == expected_col, (
        f"expected col {expected_col} on {snippet!r}, got col {semi[0].col}: {semi[0]}"
    )


def main() -> None:
    # Valid Sounio fixed-size array types and repeat literals.
    assert_no_semi_errors("var buf: [i64; 4] = [0; 4]\n")
    assert_no_semi_errors("var mat: [[f64; 3]; 3] = [[0.0; 3]; 3]\n")
    assert_no_semi_errors("var programs: [Program; 256] = [mf_empty_program(); 256]\n")

    # Escaped strings, character literals, and trailing line comments.
    assert_no_semi_errors('let s = "a\\"b;c"\n')
    assert_no_semi_errors("let ch = ';'\n")
    assert_no_semi_errors("let x = 1 // trailing comment; ok\n")

    # Invalid statement/extra semicolons at exact 1-based columns.
    assert_semi_error("let x = 1;\n", 10)
    assert_semi_error("var buf: [i64; 4] = [0; 4];\n", 27)
    assert_semi_error("let y = [{ foo(); 1 }; 4]\n", 17)
    assert_semi_error("let z = [1; 2; 3]\n", 14)
    assert_semi_error("fn f<'a>(x: &'a i64) { let y = 1; }\n", 33)

    # Auto-fix strips only invalid semicolons while keeping valid array syntax.
    fixed, n_fixes = sounio_lint.apply_fixes("var buf: [i64; 4] = [0; 4];\n")
    assert fixed == "var buf: [i64; 4] = [0; 4]\n", f"unexpected fix: {fixed!r}"
    assert n_fixes == 1, f"expected 1 fix, got {n_fixes}"

    fixed2, n_fixes2 = sounio_lint.apply_fixes("let y = [{ foo(); 1 }; 4];\n")
    assert fixed2 == "let y = [{ foo() 1 }; 4]\n", f"unexpected fix2: {fixed2!r}"
    assert n_fixes2 == 2, f"expected 2 fixes, got {n_fixes2}"

    # Verify our compiler file no longer triggers false-positive [no_semicolons].
    module_frontend = LINT_PATH.parents[2] / "self-hosted/compiler/module_frontend.sio"
    res = sounio_lint.lint(module_frontend.read_text(encoding="utf-8"), str(module_frontend))
    semi_mf = [d for d in res.errors if d.rule == "no_semicolons"]
    assert not semi_mf, f"unexpected no_semicolons in module_frontend.sio: {semi_mf[:5]}"

    print("SOUNIO_LINT_TEST_OK")


if __name__ == "__main__":
    main()
