"""Check original diagnostics and executable partners independently of parity."""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

from engine_parity_compare import read_rows

ROOT = Path(__file__).resolve().parents[2]
PASS = ROOT / "tests/run-pass"
LEDGER = ROOT / "docs/evidence/engine-parity/absolute-historical.tsv"
# Each tuple requires a compiler refusal with all listed fragments. A string
# requires a clean build, exit zero and that exact stdout (including newlines).
F256 = ("f256 is not implemented on lean_single",)
CONTROL = {
    "f128_lean_single_binary128_calls": ("PASS f128_lean_single_binary128_calls\n", ("[E248]",)),
    "madaros_global_zero_initializer_order": ("GLOBAL_ZERO_ORDER_OK\n", ("[E309]",)),
    "ns_indirect_call_top_trace": ("ns-indirect-call: PASS\n", ("[E230]", "[E002]")),
    "ns_source_cap_unknown_trace": ("ns-source-cap: PASS\n", ("[E230]", "[E178]")),
    "ns_unknown_absorb_trace": ("ns-unknown-absorb: PASS\n", ("[E230]",)),
    "f256_v0b_literal_forms": (F256, ""),
    "f128_v0b_literal_smoke": (("not exactly representable",), ("not exactly representable",)),
    "f256_v0e2_arith_check": (F256, ("softfloat lowering is not implemented",)),
    "ns_call_projection_top_trace": (("[P0003]",), ("[E230]",)),
    "ns_env_join_overflow_trace": (("requires with Correlated",), ("[E230]",)),
    "ns_loop_widen_top_trace": (("[P0003]",), ("[E230]",)),
    "vec_new_nonexistent_type_eval_zero": (("[E200]",), ("[E266]",)),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expected_output(stem):
    lines = []
    if "_v0b_literal_" in stem:
        width = stem.split("_")[0]
        corpus = ROOT / f"tests/vectors/f128_f256/literal_boundary_{width}.jsonl"
        for line in corpus.read_text().splitlines():
            limbs = json.loads(line)["expected"]["limbs"]
            lines.append(":".join(f"{v % (1 << 64):016x}" for v in limbs))
        require(len(lines) == {"f128": 53, "f256": 49}[width], "incomplete MPFR corpus")
    return "\n".join(lines + ["PASS pair " + stem, ""])


def check_inventory(results):
    with LEDGER.open() as stream:
        historical = [row["path"] for row in csv.DictReader(stream, delimiter="\t")]
    require(len(historical) == len(set(historical)) == 551, "historical ledger changed")
    require(set(historical) <= results.keys(), "missing historical input")
    pins = json.loads((ROOT / "tests/engine_parity_controls.json").read_text())
    require(pins.keys() == CONTROL.keys(), "unpaired control")
    for stem, digest in pins.items():
        path = PASS / (stem + ".sio")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f"changed control {stem}")
        pair = "tests/run-pass/parity_pair_" + stem + ".sio"
        require(results.get(pair) == "AGREE", f"partner missing or failed: {stem}")
    originals = {f"tests/run-pass/{s}.sio" for s in CONTROL}
    require(originals <= set(historical), "untracked control")
    require(all(v == "AGREE" for k, v in results.items() if k not in originals),
            "non-control disagreement")
    return sum(results[k] == "AGREE" for k in historical)


def limit_build():
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = 8000000 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (cap if soft == resource.RLIM_INFINITY else min(soft, cap), hard))


def observe(compiler, madaros, path, expected, timeout, target=""):
    label = f"{compiler} {path.name}"
    with tempfile.TemporaryDirectory() as tmp:
        elf = Path(tmp) / "probe"
        command = [compiler, str(path.relative_to(ROOT))]
        if madaros and target:
            command = [compiler, "build", command[1], "--target", target]
        if madaros:
            command.append("-o")
        build = subprocess.run([*command, elf], capture_output=True, timeout=timeout,
                               preexec_fn=limit_build)
        log = build.stdout + build.stderr
        if isinstance(expected, tuple):
            require(build.returncode == 1 and not elf.exists()
                    and all(x.encode() in log for x in expected)
                    and (not (madaros and path.stem.startswith("ns_")) or
                         all(any(line.startswith(b"error" + x.encode()) for line in log.splitlines())
                             for x in expected)),
                    f"{label} expected refusal {expected}, got {build.returncode}: {log[-600:]!r}")
            return
        require(build.returncode == 0 and elf.is_file(), f"{label} build failed: {log[-600:]!r}")
        elf.chmod(0o700)
        if sys.platform == "darwin" and madaros:
            kind = subprocess.check_output(["file", "-b", elf], timeout=timeout)
            if b"Mach-O" in kind:
                subprocess.run(["codesign", "-s", "-", "-f", elf], check=True, timeout=timeout)
        run = subprocess.run([elf], capture_output=True, timeout=timeout)
        require(run.returncode == 0 and run.stdout == expected.encode(),
                f"{label} oracle failed: rc={run.returncode} stdout={run.stdout[:200]!r}")


def check_trace(stem, trace):
    def handles(key):
        prefix = f"NS_TRACE {key}="
        return [int(line[len(prefix):]) for line in trace.splitlines() if line.startswith(prefix)]

    calls = handles("call")
    issued = handles("measure")
    valid = False
    if stem == "ns_call_projection_top_trace":
        valid = (len(issued) == 3 and len(calls) == 3 and calls[:2] == [issued[1]] * 2
                 and calls[2] != issued[1] and calls[2] > 0)
    elif stem == "ns_env_join_overflow_trace":
        valid = calls == [-1] and -1 in handles("env_join_overflow")
    elif stem == "ns_indirect_call_top_trace":
        valid = len(issued) == 2 and issued[-1] > 0 and calls == [issued[-1], -1, -1]
    elif stem == "ns_loop_widen_top_trace":
        valid = calls == [-1, -1] and handles("loop_prewiden").count(-1) >= 2
    elif stem == "ns_source_cap_unknown_trace":
        valid = (len(set(issued)) == len(issued) == 256 and min(issued) > 0
                 and calls == [issued[-1], issued[-2]])
    elif stem == "ns_unknown_absorb_trace":
        valid = len(calls) >= 2 and set(calls) == {-1}
    require(valid, f"{stem} provenance mismatch: calls={calls}")


def trace_partner(stem, mad, seconds, target=""):
    path = f"tests/run-pass/parity_pair_{stem}.sio"
    command = [mad, "--check", path, "--target", target] if target else [mad, "check", path]
    result = subprocess.run(command, capture_output=True, text=True,
                            timeout=seconds, check=True,
                            env={**os.environ, "SOUNIO_NS_TRACE": "1"})
    check_trace(stem, result.stdout + result.stderr)


def suite_controls():
    # All six files retain their historical headers byte for byte.
    pins = json.loads((ROOT / "tests/engine_parity_controls.json").read_text())
    paths = {}
    for stem in CONTROL:
        if stem.startswith("ns_"):
            original = PASS / f"{stem}.sio"
            require(hashlib.sha256(original.read_bytes()).hexdigest() == pins[stem],
                    f"changed control {stem}")
            paths[str(original.relative_to(ROOT))] = stem
    require(len(paths) == 6, "missing NS suite controls")
    return paths


def suite_check(path, mad, seconds, target):
    require(not os.environ.get("SOUNIO_NS_DISABLE"), "default noise checker required")
    stem = suite_controls()[path]
    expected = CONTROL[stem][1]
    require(isinstance(expected, tuple) and "[E230]" in expected, "missing N3 refusal")
    observe(mad, True, ROOT / path, expected, seconds, target)
    trace_partner(stem, mad, seconds, target)
    observe(mad, True, PASS / f"parity_pair_{stem}.sio", expected_output(stem), seconds, target)
    print(f"{stem}: refused {expected}, trace and executable partner passed")


def check_derived_scalars(mad, seconds):
    # The #4159 witness projected two clocks and discarded their obligations.
    # Keep its exact bytes as a refusal alongside the executable matrix row.
    fixtures = ROOT / "scripts/ci/fixtures/adr034"
    original = fixtures / "original.sio"
    require(hashlib.sha256(original.read_bytes()).hexdigest() ==
            "d1ea4e66229acc2214d29f6f470a37f01b6d056057c1fd5147745ecd4bb6abc3",
            "changed ADR-034 witness")
    observe(mad, True, original, ("error[E383]",), seconds)
    for clock in ("now", "seal"):
        observe(mad, True, fixtures / f"equal_{clock}.sio", "DERIVED SCALARS PASS\n", seconds)
        conflict = ROOT / f"tests/compile-fail/adr034_e384_derived_{clock}.sio"
        observe(mad, True, conflict, ("error[E384]",), seconds)
    print("[engine-parity] ADR-034 original E383, two equal and two conflicting clocks verified")


def main():
    os.chdir(ROOT)
    if sys.argv[1:] == ["--suite-controls"]:
        print(*suite_controls(), sep="\n")
        return
    if sys.argv[1] == "--suite-check":
        path, mad, timeout, target = sys.argv[2:]
        suite_check(path, mad, int(timeout), target)
        return
    lean, mad, seconds, matrix = sys.argv[1:]
    require(not os.environ.get("SOUNIO_NS_DISABLE"), "default noise checker required")
    count = check_inventory(read_rows(Path(matrix)))
    check_derived_scalars(mad, int(seconds))
    for stem, original in CONTROL.items():
        if stem.startswith("ns_"):
            trace_partner(stem, mad, int(seconds))
        for index, compiler in enumerate([lean, mad]):
            observe(compiler, index == 1, PASS / f"{stem}.sio", original[index], int(seconds))
            observe(compiler, index == 1, PASS / f"parity_pair_{stem}.sio",
                    expected_output(stem), int(seconds))
    print(f"[engine-parity] historical={count}/551 executable-partners={len(CONTROL)}/12 "
          "original-contracts=12/12")


if __name__ == "__main__":
    main()
