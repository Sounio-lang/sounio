#!/usr/bin/env python3
"""Build the L2 slice with L1 and compare its native behavior with lean_single."""

import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

from l1_diff import MEMORY, MODEL, ROOT, SPOROS, build_l1, require, run


def expected_elf(status):
    # ELF64 ET_EXEC, one readable/executable PT_LOAD, no section table.
    # The program invokes Linux exit(status).
    code = bytes.fromhex("b8 3c 00 00 00 bf") + struct.pack("<I", status) + b"\x0f\x05"
    ident = bytes.fromhex("7f 45 4c 46 02 01 01") + bytes(9)
    base = 0x400000
    entry_offset = 120
    header = struct.pack(
        "<16sHHIQQQIHHHHHH", ident, 2, 62, 1, base + entry_offset,
        64, 0, 0, 64, 56, 1, 0, 0, 0,
    )
    size = entry_offset + len(code)
    segment = struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, size, size, 4096)
    return header + segment + code


def native_result(program):
    program.chmod(0o700)
    return run(program, b"")


def pinned_lean_single():
    seed = ROOT / "bin/souc-lean-single-x86_64"
    receipt = seed.with_suffix(".SeedReceipt.json")
    require(seed.is_file() and os.access(seed, os.X_OK),
            f"missing or non-executable lean_single seed {seed}")
    require(receipt.is_file(), f"missing lean_single seed receipt {receipt}")
    expected = json.loads(receipt.read_text(encoding="utf-8"))["output_seed"]
    sha256 = hashlib.sha256(seed.read_bytes()).hexdigest()
    require(expected["path"] == seed.relative_to(ROOT).as_posix()
            and expected["sha256"] == sha256,
            f"lean_single seed does not match its receipt (SHA-256 {sha256})")
    print(f"L2_ORACLE lean_single_sha256={sha256}")
    return seed


def reference(souc, text, work, name, expected_status):
    source = work / f"{name}.sio"
    program = work / f"{name}.lean-single.elf"
    source.write_bytes(text)
    result = subprocess.run(
        [souc, source, program], cwd=ROOT, capture_output=True, timeout=15,
    )
    if expected_status is None:
        require(result.returncode == 1 and not program.exists(),
                f"{name}: lean_single did not reject the malformed source "
                f"(exit {result.returncode}, output file {program.exists()})")
        return None
    require(result.returncode == 0 and program.is_file(),
            f"{name}: lean_single build failed: "
            f"{(result.stdout + result.stderr).decode(errors='replace').rstrip()}")
    execution = native_result(program)
    require(execution == (expected_status, b""),
            f"{name}: unexpected lean_single native result {execution!r}")
    return execution


def check_acceptances(vm, compiler, souc, work):
    digest = hashlib.sha256()
    for n in range(100):
        name = f"exit-{n:02d}"
        text = f"fn main() -> i64 {{ {n:02d} }}".encode("ascii")
        expected = expected_elf(n)
        first = run(vm, text, compiler, MEMORY)
        second = run(vm, text, compiler, MEMORY)
        require(first == second == (0, expected),
                f"{name}: emitted bytes or exit status differ from the expected ELF")
        output = work / f"{name}.l2.elf"
        output.write_bytes(first[1])
        require(native_result(output) == reference(souc, text, work, name, n),
                f"{name}: native L2 and lean_single behavior differ")
        digest.update(first[1])
    return digest.hexdigest()


def check_refusals(vm, compiler, souc, work):
    # The three boundary cases are outside this slice. Record the behavior of
    # the full compiler separately from cases where both compilers reject.
    witnesses = (
        ("non-decimal", b"fn main() -> i64 { 4x }", None),
        ("truncated", b"fn main() -> i64 { 42", None),
        ("invalid-expression", b"fn main() -> i64 { ? }", None),
        ("one-digit", b"fn main() -> i64 { 7 }", 7),
        ("trailing-newline", b"fn main() -> i64 { 42 }\n", 42),
        ("trailing-token", b"fn main() -> i64 { 42 }!", 42),
    )
    shared = excluded = 0
    for name, text, reference_status in witnesses:
        require(run(vm, text, compiler, MEMORY) == (1, b""),
                f"{name}: expected L2 exit 1 with empty output")
        reference(souc, text, work, name, reference_status)
        if reference_status is None:
            shared += 1
        else:
            excluded += 1
            print(f"L2_SCOPE_REFUSAL {name} lean_single_native_exit={reference_status}")
    return shared, excluded


def main():
    require(platform.system() == "Linux" and platform.machine() == "x86_64",
            "L2 native gate requires Linux x86-64")
    source_path = SPOROS / "l2.sexp"
    require(source_path.is_file(), "missing L2 source")
    souc = pinned_lean_single()
    vm = MODEL / "sporos_vm"
    with tempfile.TemporaryDirectory(prefix="sporos-l2-") as name:
        work = Path(name)
        _, l1 = build_l1(work, (SPOROS / "l1.sexp").read_bytes())
        source = source_path.read_bytes()
        rc, image = run(vm, source, l1, MEMORY)
        require(rc == 0 and image.startswith(b"SPR1"), "L1 refused L2 source")
        require(run(MODEL / "spr1_check", image)[0] == 0, "spr1_check refused the L2 image")
        compiler = work / "l2.spb"
        compiler.write_bytes(image)
        digest = check_acceptances(vm, compiler, souc, work)
        shared, excluded = check_refusals(vm, compiler, souc, work)
        print(f"L2_DIFF_PASS accepted=100 shared_refusals={shared} scope_refusals={excluded} "
              f"elf_bytes={len(expected_elf(0))} elf_corpus_sha256={digest} "
              f"l2_spr1_sha256={hashlib.sha256(image).hexdigest()}")


if __name__ == "__main__":
    main()
