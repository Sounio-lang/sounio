"""Measure native Sounio record streams on Linux x86-64. Python checks the bytes."""
import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from packed_layout import Layout

MULT = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1


def source(layout, dense):
    d, n = layout.width, layout.count
    size = n if dense else layout.words
    # Width zero has no memory operations and no allocated record array.
    storage = f"var DATA: [i64; {size}] = [0; {size}]" if size else ""
    addr = f"""
        let bitpos = i * {d}
        let j = bitpos >> 6
        let off = bitpos & 63
        var hi: i64 = 0
        if off + {d} > 64 {{ hi = DATA[j + 1] }}
"""
    write = addr + f"""
        let pair = put(DATA[j], hi, off, tag)
        DATA[j] = pair.0
        if off + {d} > 64 {{ DATA[j + 1] = pair.1 }}
"""
    read = addr + "        let tag = get(DATA[j], hi, off)"
    if not d:
        write, read = "let pair = put(0, 0, 0, tag)", "let tag = get(0, 0, 0)"
    if dense:
        write, read = "DATA[i] = tag", "let tag = DATA[i]"
    emit = f"if syscall6(1, 1, &! DATA, {size*8}, 0, 0, 0) != {size*8} {{ return 4 }}" if size else ""
    return f"""
{storage}
var TS: [i64; 2] = [0; 2]
fn now_ns() -> i64 with IO, Mut, Panic, Div {{
    let rc = syscall6(228, 1, &! TS, 0, 0, 0, 0)
    TS[0] * 1000000000 + TS[1]
}}
@information_recoverable(record = save, inverse = undo, pack = put, unpack = get)
fn f(s: i64) -> i64 {{ wrapping_mul(s, {hex((1 << d) & MASK)}) }}
fn main() -> i32 with IO, Mut, Panic, Div {{
    var i: i64 = 0
    let a = now_ns()
    while i < {n} {{
        let tag = save(wrapping_mul(i, {hex(MULT)}))
        {write}
        i = i + 1
    }}
    let b = now_ns()
    i = 0
    var checksum: i64 = 0
    while i < {n} {{
        {read}
        checksum = checksum ^ tag
        i = i + 1
    }}
    let c = now_ns()
    i = 0
    while i < {n} {{
        {read}
        let s = wrapping_mul(i, {hex(MULT)})
        if undo(f(s){", tag" if d else ""}) != s {{ return 3 }}
        i = i + 1
    }}
    {emit}
    print_int(b - a)
    print(" ")
    print_int(c - b)
    print(" ")
    print_int(checksum)
    print("\\n")
    0
}}
"""


def reference(layout, dense):
    width = 64 if dense else layout.width
    data = bytearray()
    checksum = pending = bits = 0
    for i in range(layout.count):
        tag = ((i * MULT) & MASK) >> (64 - layout.width)
        checksum ^= tag
        pending |= tag << bits
        bits += width
        if bits >= 64:
            data.extend((pending & MASK).to_bytes(8, "little"))
            bits -= 64
            pending >>= 64
    if bits:
        data.extend(pending.to_bytes(8, "little"))
    return data, checksum


def measure(compiler, layout, dense, repeats):
    expected, checksum = reference(layout, dense)
    assert len(expected) == (layout.count if dense else layout.words) * 8
    samples = []
    with TemporaryDirectory() as tmp:
        src, out, result = (Path(tmp, n) for n in ("bench.sio", "prog", "result"))
        src.write_text(source(layout, dense))
        build = subprocess.run([compiler, "build", src, "-o", out], text=True, timeout=120,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if build.returncode:
            raise RuntimeError(build.stdout[-1200:])
        out.chmod(0o700)
        for trial in range(repeats + 1):
            with result.open("wb") as stream:
                subprocess.run([out], check=True, timeout=60, stdout=stream)
            raw = result.read_bytes()
            if raw[:len(expected)] != expected:
                raise ValueError(f"incorrect {layout} dense={dense}")
            write, read, actual = map(int, raw[len(expected):].split())
            if min(write, read) <= 0 or actual & MASK != checksum:
                raise ValueError("clock or checksum mismatch")
            if trial:
                samples.append([write, read])
    rates = [round(layout.count * 1000 / statistics.median(col), 3) for col in zip(*samples)]
    return dict(bytes=len(expected), sha256=hashlib.sha256(expected).hexdigest(),
                write_read_ns=samples, write_Mps=rates[0], read_Mps=rates[1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=int, default=1 << 20)
    cli.add_argument("--repeats", type=int, default=5)
    cli.add_argument("--widths", type=int, nargs="+", default=[0, 1, 2, 5, 8, 32, 64])
    args = cli.parse_args()
    if args.count < 1 or args.repeats < 1:
        cli.error("positive count and repeats required")
    compiler = Path(os.environ["MADAROS_RAW_BIN"]).resolve()
    runs = []
    for width in args.widths:
        layout = Layout(width, args.count)
        runs.append(dict(layout=layout.plan(),
                         dense=measure(compiler, layout, True, args.repeats),
                         packed=measure(compiler, layout, False, args.repeats)))
    print(json.dumps(dict(system=platform.platform(), cpu=sorted(os.sched_getaffinity(0)),
                          compiler_sha256=hashlib.sha256(compiler.read_bytes()).hexdigest(),
                          runs=runs), indent=2))
