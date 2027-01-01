"""Protect every path in the MZ+ census and reject newly silent suite members."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MANIFEST = Path("tests/known_failures/madaros_coverage.tsv")


def header(path):
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line == "//":
            continue
        if not line.startswith(("// ", "//\t", "//@ ")):
            break
        if line.startswith("//@ "):
            yield line[4:]


def classify(path, controls):
    tags = list(header(path))
    if any(tag.startswith("skip-if") for tag in tags):
        raise ValueError(f"{path} conditional skip is not a mandatory route")
    if path in controls:
        return "ns-pair"
    if any(re.match(r"ignore\b", tag) for tag in tags):
        return "ignore"
    if any(tag.startswith("known-failure") for tag in tags):
        raise ValueError(f"{path} unverified known failure")
    sidecar = Path(path + ".stdout")
    if sidecar.is_symlink() or (sidecar.exists() and (not sidecar.is_file() or not sidecar.stat().st_size)):
        raise ValueError(f"{path} invalid stdout sidecar")
    if sidecar.is_file():
        tags.append("run-pass")
    if not any(re.match(r"run-refusal: [A-Z][A-Z0-9_]+$|(?:run-pass|compile-fail|typecheck-fail|check-only)(?:\s|$)", t)
               for t in tags):
        raise ValueError(f"{path} missing suite mode")
    req = [t.split(":", 1)[1].strip() for t in tags if t.startswith("requires:")]
    if len(req) > 1:
        raise ValueError(f"{path} conflicting requirements")
    return req[0] if req else "both"


def verify(paths, controls):
    pins = {}
    for row in MANIFEST.read_text().splitlines()[1:]:
        path, before, route, digest = row.split("\t")
        if path in pins or not before:
            raise ValueError(f"bad census row {row}")
        pins[path] = route, digest
    if len(pins) != 318 or len(set(paths)) != len(paths):
        raise ValueError("invalid census or duplicate harness path")
    missing = (pins.keys() | controls) - set(paths)
    if missing:
        raise ValueError(f"paths missing from harness {sorted(missing)}")
    # Seven census members are imported modules without a main. Ensure
    # each remains part of an executable test on Madaros.
    imported = set()
    for path in paths:
        if not path.startswith("tests/run-pass/"):
            continue
        if classify(path, controls) not in {"both", "madaros"} or "run-pass" not in header(path):
            continue
        imported.update(re.findall(r"^use (imported_\w+)::", Path(path).read_text(), re.M))
    counts = Counter()
    for path in paths:
        route = classify(path, controls)
        if path not in pins:
            if route not in {"both", "madaros", "ns-pair"}:
                raise ValueError(f"{path} new Madaros skip ({route})")
            continue
        expected, digest = pins[path]
        if route != expected:
            raise ValueError(f"{path} route changed from {expected} to {route}")
        if route in {"lean_single", "ignore"} and sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"{path} excluded source changed, re-evaluate on both engines")
        if path.startswith("tests/run-pass/imported_") and route == "ignore" and Path(path).stem not in imported:
            raise ValueError(f"{path} orphaned import fixture")
        counts[route] += 1
    print("Madaros coverage", len(paths), "suite paths, historical 318", dict(counts))


if __name__ == "__main__":
    def lines(*args):
        return subprocess.check_output(args, text=True).splitlines()

    with tempfile.TemporaryDirectory() as tmp:
        witness = Path(tmp) / "conditional.sio"
        for condition in ("ci-only", "no-gpu", "no-llvm"):
            witness.write_text(f"//@ run-pass\n//@ skip-if: {condition}\nfn main() {{}}\n")
            try:
                classify(str(witness), set())
            except ValueError as error:
                if "conditional skip" not in str(error):
                    raise
            else:
                raise ValueError(f"accepted a conditional skip: {condition}")

    verify(lines("bash", "scripts/run_sio_test_suite.sh", "--list-tests"),
           set(lines(sys.executable, "scripts/ci/engine_parity_pairs.py", "--suite-controls")))
