#!/usr/bin/env python3
"""Prepare a Sporos compiler candidate and verify its whole-source DDC."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile


INPUT_FILES = ("seed.elf", "lean_single.sio", "l1-0.spb", "l1.spb", "l2.spb", "X.elf", "l2_ddc.py")
GENERATIONS = range(2, 8)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def prepare(packet, seed, receipt_path):
    # Only preparation needs the repository. Verification runs on a worker.
    from l1_diff import MEMORY, MODEL, ROOT, SPOROS, build_l1, run

    if seed is None:
        seed = ROOT / "bin/souc-lean-single-x86_64"
        receipt_path = seed.with_suffix(".SeedReceipt.json")
    seed_record = json.loads(receipt_path.read_text(encoding="utf-8"))
    seed_bytes = seed.read_bytes()
    expected_seed = seed_record["output_seed"]
    require(len(seed_bytes) == expected_seed["bytes"]
            and sha256(seed_bytes) == expected_seed["sha256"],
            "reference seed does not match its receipt")

    packet.mkdir()
    source = (ROOT / "self-hosted/compiler/lean_single.sio").read_bytes()
    l1_source = (SPOROS / "l1.sexp").read_bytes()
    l2_source = (SPOROS / "l2.sexp").read_bytes()
    vm = MODEL / "sporos_vm"
    with tempfile.TemporaryDirectory(prefix="sporos-ddc-prepare-") as scratch:
        work = Path(scratch)
        l10, l1 = build_l1(work, l1_source)
        require(run(vm, l1_source, l1, MEMORY) == (0, l1.read_bytes()),
                "L1 did not assemble itself byte for byte")
        status, image = run(vm, l2_source, l1, MEMORY)
        require(status == 0 and image.startswith(b"SPR1")
                and run(MODEL / "spr1_check", image)[0] == 0,
                "L1 did not build a valid L2 image")
        l2 = work / "l2.spb"
        l2.write_bytes(image)
        first = run(vm, source, l2, MEMORY)
        require(first[0] == 0 and first[1].startswith(b"\x7fELF")
                and run(vm, source, l2, MEMORY) == first,
                "L2 did not reproduce the full compiler ELF byte for byte")
        require(first[1] != seed_bytes, "DDC requires distinct starting compiler ELFs")
        shutil.copyfile(l10, packet / "l1-0.spb")
        shutil.copyfile(l1, packet / "l1.spb")
        shutil.copyfile(l2, packet / "l2.spb")
        (packet / "X.elf").write_bytes(first[1])

    (packet / "seed.elf").write_bytes(seed_bytes)
    (packet / "lean_single.sio").write_bytes(source)
    shutil.copyfile(Path(__file__), packet / "l2_ddc.py")
    write_json(packet / "inputs.json", {
        "checkout_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "reference_recorded_source_sha256": seed_record["source"]["sha256"],
        "spr1_memory_bytes": int(MEMORY),
        "input_sha256": {name: sha256((packet / name).read_bytes()) for name in INPUT_FILES},
    })
    print(f"SPOROS_DDC_PREPARED {packet}")


def compile_source(compiler, work, label, diagnostic=False):
    output = work / "compiler.elf"
    require(not output.exists(), f"stale compiler output before {label}")
    flags = ["--debug-fn-map"] if diagnostic else []
    with (work / f"{label}.log").open("wb") as stdout, (work / f"{label}.stderr").open("wb") as stderr:
        completed = subprocess.run([compiler, "lean_single.sio", output.name, *flags],
                                   cwd=work, stdout=stdout, stderr=stderr, timeout=180)
    require(completed.returncode == 0 and output.is_file(),
            f"{label} failed with status {completed.returncode}. See {work / (label + '.log')}")
    with output.open("rb") as stream:
        require(stream.read(4) == b"\x7fELF", f"{label} did not produce an ELF")
    target = work / f"{label}.elf"
    output.rename(target)
    target.chmod(0o700)
    return target


def function_intervals(elf, log):
    header = struct.unpack_from("<16sHHIQQQIHHHHHH", elf)
    require(header[0][:6] == b"\x7fELF\x02\x01" and header[2] == 62,
            "function map requires a Linux x86-64 ELF")
    entry, phoff, phsize, phcount = header[4], header[5], header[9], header[10]
    segments = [struct.unpack_from("<IIQQQQQQ", elf, phoff + i * phsize) for i in range(phcount)]
    loads = [segment for segment in segments if segment[:2] == (1, 5)]
    require(len(loads) == 1, "expected one executable segment")
    _, _, offset, address, _, size, _, _ = loads[0]
    # write_elf places CD after the 4096-byte ELF header area. FN_OFF
    # is relative to CD, and TRAMP_OFF is the ELF entry offset in CD.
    code_start = offset + 4096
    entry_file = offset + entry - address
    require(code_start < entry_file < offset + size <= len(elf), "invalid ELF code bounds")
    cut = entry_file - code_start

    trace = log.read_text(encoding="utf-8")
    records = re.findall(r"^fnmap fn=(\d+) off=(-?\d+) name=(.*)$", trace, re.M)
    count = re.findall(r"^compile: fns=(\d+)\b", trace, re.M)
    require(len(count) == 1 and int(count[0]) == len(records) > 0
            and {int(index) for index, _, _ in records} == set(range(len(records))),
            "incomplete or duplicate function map")
    starts = sorted((int(start), int(index), name) for index, start, name in records)
    require(all(0 <= start < cut for start, _, _ in starts), "function map offset outside code")
    ends = [offset for offset, _, _ in starts[1:]] + [cut]
    rows = [(index, name, start, end - start, sha256(elf[code_start + start:code_start + end]))
            for (start, index, name), end in zip(starts, ends, strict=True)]
    return rows, starts[0][0], offset + size - entry_file


def verify(packet, work):
    require(platform.system() == "Linux" and platform.machine() == "x86_64",
            "native verification requires Linux x86-64")
    manifest = json.loads((packet / "inputs.json").read_text(encoding="utf-8"))
    for name in INPUT_FILES:
        require(sha256((packet / name).read_bytes()) == manifest["input_sha256"][name],
                f"input hash differs for {name}")
    require(sha256(Path(__file__).read_bytes()) == manifest["input_sha256"]["l2_ddc.py"],
            "verifier differs from the packaged verifier")
    require(manifest["input_sha256"]["X.elf"] != manifest["input_sha256"]["seed.elf"],
            "DDC requires distinct starting compiler ELFs")

    work.mkdir()
    for name in ("X.elf", "seed.elf", "lean_single.sio"):
        shutil.copyfile(packet / name, work / name)
    for name in ("X.elf", "seed.elf"):
        (work / name).chmod(0o700)

    reference = compile_source(work / "seed.elf", work, "reference").read_bytes()
    compiler = work / "X.elf"
    baseline_map = None
    for generation in GENERATIONS:
        label = f"gen{generation}"
        successor = compile_source(compiler, work, label)
        actual = successor.read_bytes()
        require(actual == reference, f"{label} differs byte for byte from the reference output")
        mapped = compile_source(compiler, work, f"{label}-map", diagnostic=True)
        require(mapped.read_bytes() == actual, f"{label} function-map flag changed emitted bytes")
        rows = function_intervals(actual, work / f"{label}-map.log")
        if baseline_map is None:
            baseline_map = rows
        require(rows == baseline_map, f"{label} function intervals changed")
        compiler = successor
        print(f"{label} {sha256(actual)}", flush=True)

    rows, prefix, suffix = baseline_map
    table = work / "function-intervals.tsv"
    with table.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["function_index", "name", "code_offset", "size_bytes", "sha256_gen2_to_gen7"])
        writer.writerows(rows)

    write_json(work / "receipt.json", {
        "status": "SPOROS_DDC_PASS",
        "inputs": manifest,
        "comparison": ["reference.elf", *[f"gen{g}.elf" for g in GENERATIONS]],
        "bytes": len(reference),
        "sha256": sha256(reference),
        "function_intervals": {
            "method": "adjacent FN_OFF starts up to ELF entry",
            "rows": len(rows),
            "nonempty": sum(size > 0 for _, _, _, size, _ in rows),
            "code_prefix_bytes": prefix,
            "entry_and_suffix_bytes": suffix,
            "sha256": sha256(table.read_bytes()),
        },
    })
    print(f"SPOROS_DDC_PASS {work / 'receipt.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    preparation = actions.add_parser("prepare", help="build and seal the input packet")
    preparation.add_argument("packet", type=Path)
    preparation.add_argument("--seed", type=Path)
    preparation.add_argument("--seed-receipt", type=Path)
    verification = actions.add_parser("verify", help="compare native outputs and function intervals")
    verification.add_argument("packet", type=Path)
    verification.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            require((args.seed is None) == (args.seed_receipt is None),
                    "--seed and --seed-receipt must be supplied together")
            prepare(args.packet.resolve(), args.seed, args.seed_receipt)
        else:
            verify(args.packet.resolve(), args.output.resolve())
    except (OSError, ValueError, KeyError, struct.error, subprocess.SubprocessError) as error:
        print(f"SPOROS_DDC_FAIL {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
