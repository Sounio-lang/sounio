#!/usr/bin/env python3
"""Build L1 with the shipped L1₀, then compare it with the Lean specification."""

import hashlib
from itertools import chain
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
FORMAL = ROOT / "formal"
MODEL = ROOT / "bootstrap/model"
SPOROS = ROOT / "bootstrap/roots/sporos"
MEMORY = os.environ.get("MSIZE", str(256 * 1024 * 1024))


def run(program, data, *args):
    result = subprocess.run(
        [program, *args], input=data, capture_output=True, timeout=60
    )
    require(not result.stderr, f"{program.name} exited {result.returncode}: "
            f"{result.stderr.decode(errors='replace').rstrip()}")
    return result.returncode, result.stdout


def require(condition, message):
    if not condition:
        raise SystemExit(f"{Path(sys.argv[0]).stem}: FAIL: {message}")


def witnesses():
    # Read the quoted source texts from the theorems, so edits to the
    # specification's witnesses cannot leave independent copies out of date.
    string = r'"(?:[^"\\]|\\.)*"'
    asm = (FORMAL / "Sporos/AsmExamples.lean").read_text()
    for name in ("tiny", "hello", "evenOdd", "implicitArg", "mixedArgs"):
        match = re.search(rf"def {name} : String :=\s*({string})", asm)
        require(match, f"missing W0 witness {name}")
        yield f"W0/{name}", json.loads(match[1].replace("\n", r"\n")).encode()
    spec = (FORMAL / "Sporos/Asm1Examples.lean").read_text()
    for number in range(1, 10):
        start = re.search(rf"^theorem w{number}\b", spec, re.M)
        require(start, f"missing theorem W{number}")
        proof = spec[start.end():].split(":= by", 1)[0]
        literals = re.findall(string, proof)
        expected = (2, 3, 1, 2, 2, 4, 2, 1, 10)
        require(len(literals) == expected[number - 1], f"W{number}: witness count changed")
        for index, literal in enumerate(literals, 1):
            yield f"W{number}/{index}", json.loads(literal).encode()


def regressions():
    yield "loop/weaken-before-following-expression", 0, (
        b"(word f ((arg (u m 1))) (((u s 1))) (local value) "
        b"(set value arg) (while (getb) (set value (band value 1))) value) "
        b"(word main () 0)"
    )
    yield "loop/nested-condition", 0, (
        b"(word f ((arg (u m 1))) (((u s 1))) (local value) (set value arg) "
        b"(while (do (while (getb) (set value (band value 1))) (getb)) "
        b"(set value (band value 1))) value) (word main () 0)"
    )
    yield "units/wide-normalisation", 0, (
        b"(forward f ((x (u m 9223372036854775807 m 2))) 0) "
        b"(word f ((y (u m 9223372036854775806 m 3))) 0) (word main () 0)"
    )
    yield "units/no-wraparound", 1, (
        b"(forward f ((x (u m 9223372036854775807 m 1))) 0) "
        b"(word f ((y (u m -9223372036854775808))) 0) (word main () 0)"
    )
    yield "labels/stack-and-return-stack", 0, (
        b"(word f () (((u) input clock)) (tor (getb)) (clock) "
        b"(rfetch) (drop (fromr)) (bor)) (word main () 0)"
    )
    yield "labels/unknown-after-valid-word", 1, (
        b"(word f () 1 (getb)) (word g () (((u) bogus)) (getb)) (word main () 0)"
    )
    names = " ".join(f"v{i}" for i in range(900)).encode()
    yield "locals/900-locals-6000-writes", 0, (
        b"(word f ((x (u m 1))) 0 (local " + names + b")"
        + b" (set v899 x)" * 6000 + b") (word main () 0)"
    )


def check_vm_fault(vm, l10_image, image_path):
    # An ordinary assembler refusal also exits 1 with empty stdout. Induce
    # a real execution fault and require the runner to reject the diagnostic.
    source = b"(word main () 0 (drop (ld8 -1)))"
    rc, image = run(vm, source, l10_image, MEMORY)
    require(rc == 0 and image.startswith(b"SPR1"), "could not assemble VM fault control")
    image_path.write_bytes(image)
    try:
        run(vm, b"", image_path, MEMORY)
    except SystemExit as error:
        require("exited 1: sporos: run failed: bounds" in str(error),
                f"unexpected VM fault control result: {error}")
    else:
        require(False, "VM fault control was treated as an assembler result")
    print("L1_VM_FAULT_CONTROL_PASS bounds diagnostic rejected")


def build_l1(work, source):
    vm = MODEL / "sporos_vm"
    checker = MODEL / "spr1_check"
    seed = work / "seed-a"
    seed.write_bytes((ROOT / "bootstrap/roots/a/seed-a").read_bytes())
    seed.chmod(0o700)
    rc, l10 = run(seed, (SPOROS / "l1-0.hex").read_bytes())
    require(rc == 0 and l10.startswith(b"SPR1"), "seed-a did not build L1₀")
    l10_image = work / "l1-0.spb"
    l10_image.write_bytes(l10)
    rc, l1 = run(vm, source, l10_image, MEMORY)
    require(rc == 0 and l1.startswith(b"SPR1"), "L1₀ refused L1 source")
    require(run(checker, l1)[0] == 0, "spr1_check refused the L1 image")
    l1_image = work / "l1.spb"
    l1_image.write_bytes(l1)
    return l10_image, l1_image


def main():
    source_path = SPOROS / "l1.sexp"
    require(source_path.is_file(), "missing L1 source")
    source = source_path.read_bytes()
    subprocess.run(
        [os.environ.get("LAKE", "lake"), "build", "sporos-asm1", "+Sporos.Asm1Examples"],
        cwd=FORMAL, check=True,
    )
    oracle = FORMAL / ".lake/build/bin/sporos-asm1"
    vm = MODEL / "sporos_vm"
    with tempfile.TemporaryDirectory(prefix="sporos-l1-") as directory:
        work = Path(directory)
        l10_image, l1_image = build_l1(work, source)
        l1 = l1_image.read_bytes()
        require(run(oracle, source) == (0, l1), "Lean disagrees on the L1 image")
        check_vm_fault(vm, l10_image, work / "vm-fault.spb")
        accepted = refused = 0
        tests = chain(((name, None, text) for name, text in witnesses()), regressions())
        for name, predicted, text in tests:
            expected = run(oracle, text)
            require(predicted is None or expected[0] == predicted,
                    f"{name}: Lean exit {expected[0]}, predicted {predicted}")
            actual = run(vm, text, l1_image, MEMORY)
            require(
                (expected[0] == 0 and expected[1].startswith(b"SPR1"))
                or expected == (1, b""),
                f"{name}: invalid oracle result (exit {expected[0]})",
            )
            require(actual == expected, f"{name}: VM exit {actual[0]}, "
                    f"Lean exit {expected[0]}, output lengths "
                    f"{len(actual[1])}/{len(expected[1])}")
            if name == "locals/900-locals-6000-writes":
                print(f"L1_LOCALS_STRESS_PASS vm_memory_bytes={MEMORY} "
                      f"locals=900 writes=6000 output_bytes={len(actual[1])}")
            if actual[0] == 0:
                accepted += 1
            else:
                refused += 1
        require(accepted and refused, "both acceptance and refusal must be exercised")
        require(run(vm, source, l1_image, MEMORY) == (0, l1), "L1 fixed point differs")
        print(f"L1_DIFF_PASS accepted={accepted} refused={refused} "
              f"fixed_point_bytes={len(l1)} sha256={hashlib.sha256(l1).hexdigest()}")


if __name__ == "__main__":
    main()
