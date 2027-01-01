#!/usr/bin/env python3
"""Compile and execute Sounio's stdlib/math/softfloat_f256.sio against ALL
4,489 external MPFR 4.2.1 binary256 vectors:
  - tests/vectors/f128_f256/f256.jsonl              (4,411 rows: add/sub/mul/div/cmp)
  - tests/vectors/f128_f256_v0d/arith_hard_f256.jsonl (50 rows: 49 wire ops + rump1988)
  - tests/vectors/f128_f256_v0d/f256_only_traps.jsonl (28 rows: direct vs wrong_path)

Claim clock: ADR-008 / ADR-009 — compiled Sounio executable checked against
committed external MPFR 4.2.1 reference vectors. Zero Python softfloat.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOUC = Path(os.environ.get("MADAROS_RAW_BIN", os.environ.get("SOUC", str(ROOT / "bin" / "souc"))))
STDLIB = Path(os.environ.get("SOUNIO_STDLIB_PATH", str(ROOT / "stdlib")))

VEC_BASE = ROOT / "tests" / "vectors" / "f128_f256" / "f256.jsonl"
VEC_HARD = ROOT / "tests" / "vectors" / "f128_f256_v0d" / "arith_hard_f256.jsonl"
VEC_TRAP = ROOT / "tests" / "vectors" / "f128_f256_v0d" / "f256_only_traps.jsonl"


def s64_lit(v: int) -> str:
    if v >= (1 << 63):
        v -= 1 << 64
    if v == -(1 << 63):
        return "(-9223372036854775807 - 1)"
    return str(v)


def f256_expr(limbs: list[int]) -> str:
    return (
        f"F256Bits {{ l0: {s64_lit(limbs[0])}, l1: {s64_lit(limbs[1])}, "
        f"l2: {s64_lit(limbs[2])}, l3: {s64_lit(limbs[3])} }}"
    )


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def build_and_run_chunk(name: str, body_lines: list[str], tmp: Path) -> tuple[int, str]:
    src = tmp / f"{name}.sio"
    elf = tmp / f"{name}.elf"
    code = [
        "use math::wide_float::{F256Bits, f256_bits_eq}",
        "use math::softfloat_f256::{",
        "    f256_bits_soft_add,",
        "    f256_bits_soft_sub,",
        "    f256_bits_soft_mul,",
        "    f256_bits_soft_div,",
        "    f256_bits_soft_sqrt,",
        "    f256_bits_soft_cmp,",
        "    f256_bits_soft_lt,",
        "    f256_bits_soft_le,",
        "    f256_bits_soft_gt,",
        "    f256_bits_soft_ge,",
        "    f256_bits_soft_eq,",
        "    f256_bits_soft_ne,",
        "    f256_bits_soft_unord,",
        "    f256_bits_soft_abs,",
        "    f256_bits_soft_neg,",
        "    f256_bits_from_i64,",
        "    f256_bits_scale_pow2,",
        "}",
        "",
        "fn emit_int(n0: i64) with IO, Mut, Panic, Div {",
        "    if n0 == 0 { print(\"0\"); return }",
        "    var n = n0",
        "    if n < 0 { print(\"-\"); n = 0 - n }",
        "    var s = \"\"",
        "    while n > 0 {",
        "        let d = n % 10",
        "        s = str_concat(str_slice(\"0123456789\", d, d + 1), s)",
        "        n = n / 10",
        "    }",
        "    print(s)",
        "}",
        "",
        "fn check_arith(op: i64, a: F256Bits, b: F256Bits, want: F256Bits, id: i64) -> i64 with IO, Mut, Panic, Div {",
        "    var got = want",
        "    if op == 0 { got = f256_bits_soft_add(a, b) }",
        "    else if op == 1 { got = f256_bits_soft_sub(a, b) }",
        "    else if op == 2 { got = f256_bits_soft_mul(a, b) }",
        "    else if op == 3 { got = f256_bits_soft_div(a, b) }",
        "    else { got = f256_bits_soft_sqrt(a) }",
        "    if !f256_bits_eq(got, want) {",
        "        print(\"FAIL_ARITH \")",
        "        emit_int(id)",
        "        println(\"\")",
        "        return 1",
        "    }",
        "    0",
        "}",
        "",
        "fn check_cmp(op: i64, a: F256Bits, b: F256Bits, want: bool, id: i64) -> i64 with IO, Mut, Panic, Div {",
        "    var got = false",
        "    if op == 0 { got = f256_bits_soft_eq(a, b) }",
        "    else if op == 1 { got = f256_bits_soft_ne(a, b) }",
        "    else if op == 2 { got = f256_bits_soft_lt(a, b) }",
        "    else if op == 3 { got = f256_bits_soft_le(a, b) }",
        "    else if op == 4 { got = f256_bits_soft_gt(a, b) }",
        "    else if op == 5 { got = f256_bits_soft_ge(a, b) }",
        "    else { got = f256_bits_soft_unord(a, b) }",
        "    if got != want {",
        "        print(\"FAIL_CMP \")",
        "        emit_int(id)",
        "        println(\"\")",
        "        return 1",
        "    }",
        "    0",
        "}",
        "",
        "fn check_trap(a: F256Bits, b: F256Bits, direct: F256Bits, wrong: F256Bits, differ: bool, id: i64) -> i64 with IO, Mut, Panic, Div {",
        "    let got = f256_bits_soft_mul(a, b)",
        "    if !f256_bits_eq(got, direct) {",
        "        print(\"FAIL_TRAP_DIRECT \")",
        "        emit_int(id)",
        "        println(\"\")",
        "        return 1",
        "    }",
        "    if differ && f256_bits_eq(got, wrong) {",
        "        print(\"FAIL_TRAP_WRONG_PATH \")",
        "        emit_int(id)",
        "        println(\"\")",
        "        return 1",
        "    }",
        "    0",
        "}",
        "",
        "fn check_rump(expected: F256Bits) -> i64 with IO, Mut, Panic, Div {",
        "    let a = f256_bits_from_i64(77617)",
        "    let b = f256_bits_from_i64(33096)",
        "    let b2 = f256_bits_soft_mul(b, b)",
        "    let b4 = f256_bits_soft_mul(b2, b2)",
        "    let b6 = f256_bits_soft_mul(b4, b2)",
        "    let b8 = f256_bits_soft_mul(b4, b4)",
        "    let a2 = f256_bits_soft_mul(a, a)",
        "    let c333_75 = f256_bits_soft_div(f256_bits_from_i64(1335), f256_bits_from_i64(4))",
        "    let c5_5 = f256_bits_soft_div(f256_bits_from_i64(11), f256_bits_from_i64(2))",
        "    let term1 = f256_bits_soft_mul(c333_75, b6)",
        "    let inner = f256_bits_soft_sub(",
        "        f256_bits_soft_sub(",
        "            f256_bits_soft_sub(f256_bits_soft_mul(f256_bits_soft_mul(f256_bits_from_i64(11), a2), b2), b6),",
        "            f256_bits_soft_mul(f256_bits_from_i64(121), b4),",
        "        ),",
        "        f256_bits_from_i64(2),",
        "    )",
        "    let term2 = f256_bits_soft_mul(a2, inner)",
        "    let term3 = f256_bits_soft_mul(c5_5, b8)",
        "    let term4 = f256_bits_soft_div(a, f256_bits_soft_mul(f256_bits_from_i64(2), b))",
        "    let got = f256_bits_soft_add(f256_bits_soft_add(f256_bits_soft_add(term1, term2), term3), term4)",
        "    let z = f256_bits_from_i64(0)",
        "    let diff = f256_bits_soft_abs(f256_bits_soft_sub(got, expected))",
        "    let tol = f256_bits_scale_pow2(f256_bits_from_i64(1), 0 - 110)",
        "    if !f256_bits_soft_lt(got, z) || !f256_bits_soft_lt(diff, tol) {",
        "        println(\"FAIL_RUMP\")",
        "        return 1",
        "    }",
        "    0",
        "}",
        "",
        "fn main() -> i32 with IO, Mut, Panic, Div {",
        "    var fails: i64 = 0",
        *body_lines,
        "    print(\"CHUNK_FAILS=\")",
        "    emit_int(fails)",
        "    println(\"\")",
        "    if fails > 0 { return 1 }",
        "    return 0",
        "}",
    ]
    src.write_text("\n".join(code) + "\n")
    env = os.environ.copy()
    env.pop("SOUC_BIN", None)
    env.pop("SOUNIO_SOUC_BIN", None)
    env["SOUNIO_STDLIB_PATH"] = str(STDLIB)
    c = subprocess.run([str(SOUC), "compile", str(src), "-o", str(elf)], env=env, capture_output=True, text=True)
    if c.returncode != 0 or not elf.is_file():
        return c.returncode or 1, f"COMPILE_FAIL {name}:\n{c.stdout}\n{c.stderr}"
    r = subprocess.run([str(elf)], env=env, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def main() -> int:
    base_rows = load_jsonl(VEC_BASE)
    hard_rows = load_jsonl(VEC_HARD)
    trap_rows = load_jsonl(VEC_TRAP)
    total = len(base_rows) + len(hard_rows) + len(trap_rows)
    assert len(base_rows) == 4411, f"unexpected f256.jsonl count: {len(base_rows)}"
    assert len(hard_rows) == 50, f"unexpected arith_hard_f256.jsonl count: {len(hard_rows)}"
    assert len(trap_rows) == 28, f"unexpected f256_only_traps.jsonl count: {len(trap_rows)}"

    op_arith = {"f256_add": 0, "f256_sub": 1, "f256_mul": 2, "f256_div": 3, "f256_sqrt": 4}
    op_cmp = {
        "f256_cmp_eq": 0, "f256_cmp_ne": 1, "f256_cmp_lt": 2,
        "f256_cmp_le": 3, "f256_cmp_gt": 4, "f256_cmp_ge": 5, "f256_cmp_unord": 6,
    }

    chunks: list[tuple[str, list[str]]] = []
    # Split base_rows by op group to keep each generated Sounio file compact and fast to compile.
    by_group: dict[str, list[str]] = {}
    for idx, r in enumerate(base_rows):
        op = r["op"]
        if op in op_arith:
            grp = op
            line = f"    fails = fails + check_arith({op_arith[op]}, {f256_expr(r['a']['limbs'])}, {f256_expr(r['b']['limbs'])}, {f256_expr(r['result']['limbs'])}, {idx})"
        elif op in op_cmp:
            grp = "f256_cmp"
            want = "true" if r["result"] else "false"
            line = f"    fails = fails + check_cmp({op_cmp[op]}, {f256_expr(r['a']['limbs'])}, {f256_expr(r['b']['limbs'])}, {want}, {idx})"
        else:
            raise ValueError(f"unsupported op {op} at row {idx}")
        by_group.setdefault(grp, []).append(line)

    for grp in ("f256_add", "f256_sub", "f256_mul", "f256_div"):
        chunks.append((grp, by_group[grp]))
    # Split cmp (2310 rows) into 3 chunks of ~770 calls.
    cmp_lines = by_group["f256_cmp"]
    for i in range(0, len(cmp_lines), 770):
        chunks.append((f"f256_cmp_{i // 770}", cmp_lines[i : i + 770]))

    hard_lines: list[str] = []
    for idx, r in enumerate(hard_rows):
        op = r["op"]
        if op == "f256_rump1988":
            hard_lines.append(f"    fails = fails + check_rump({f256_expr(r['result']['limbs'])})")
        elif op == "f256_sqrt":
            z_expr = "F256Bits { l0: 0, l1: 0, l2: 0, l3: 0 }"
            hard_lines.append(f"    fails = fails + check_arith(4, {f256_expr(r['a']['limbs'])}, {z_expr}, {f256_expr(r['result']['limbs'])}, {idx})")
        else:
            hard_lines.append(f"    fails = fails + check_arith({op_arith[op]}, {f256_expr(r['a']['limbs'])}, {f256_expr(r['b']['limbs'])}, {f256_expr(r['result']['limbs'])}, {idx})")
    chunks.append(("f256_hard", hard_lines))

    trap_lines: list[str] = []
    for idx, r in enumerate(trap_rows):
        differ = "true" if r["paths_differ"] else "false"
        trap_lines.append(
            f"    fails = fails + check_trap({f256_expr(r['a']['limbs'])}, {f256_expr(r['b']['limbs'])}, "
            f"{f256_expr(r['result_direct']['limbs'])}, {f256_expr(r['result_wrong_path']['limbs'])}, {differ}, {idx})"
        )
    chunks.append(("f256_traps", trap_lines))

    failed_chunks = 0
    with tempfile.TemporaryDirectory(prefix="sounio-f256-mpfr.") as td:
        tmp = Path(td)
        for name, lines in chunks:
            rc, out = build_and_run_chunk(name, lines, tmp)
            if rc != 0:
                failed_chunks += 1
                print(f"FAIL chunk={name} count={len(lines)} rc={rc}")
                for line in out.splitlines()[:30]:
                    print(f"  {line}")
            else:
                print(f"PASS chunk={name} count={len(lines)}")

    if failed_chunks == 0:
        print(f"PASS verify_sounio_f256_mpfr_corpora vectors={total} base={len(base_rows)} hard={len(hard_rows)} traps={len(trap_rows)} failed_chunks=0")
        return 0
    print(f"FAIL verify_sounio_f256_mpfr_corpora failed_chunks={failed_chunks} vectors={total}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
