"""Drive the native HR10.1 executable. Only the test owns the reference multiset."""
import argparse
import gzip
import hashlib
import json
import random
import runpy
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REMOVE, QUERY, RESET = 1 << 32, 2 << 32, 3 << 32
round_exact = runpy.run_path(str(ROOT / "benchmarks/gpu/adr044_cross_silicon_reproducible_reduction.py"))[
    "exact_rational_f32_sum_bits"
]


def snapshot(live):
    # Rebuild from the remaining words, independently of insertion order.
    s = [0] * 15
    for word in live:
        sign, mag = divmod(word, 1 << 31)
        exp, frac = divmod(mag, 1 << 23)
        if exp == 255:
            s[10 if frac else 11 + sign] += 1
            continue
        s[13 if word == 1 << 31 else 14] += 1
        limb, shift = divmod(max(0, exp - 1), 32)
        high, low = divmod((frac + ((1 << 23) if exp else 0)) << shift, 1 << 32)
        s[limb] += -low if sign else low
        s[limb + 1] += -high if sign else high
    return s + [round_exact(live)]


def run_trace(executable, commands):
    with tempfile.TemporaryDirectory() as tmp:
        payload = "".join(f"{stream}{cmd:+017x}" for stream, cmd in commands)
        Path(tmp, "events").write_text(payload, encoding="ascii")
        lines = subprocess.check_output([str(executable)], cwd=tmp, timeout=90).splitlines()
    if not lines or int(lines.pop()) != len(commands):
        raise ValueError("incomplete command stream")
    return [list(map(int, line.split())) for line in lines]


def verify(executable, commands):
    live = {"A": [], "B": []}
    refs = []
    for stream, cmd in commands:
        words = live[stream]
        if cmd == RESET:
            words.clear()
        elif cmd == QUERY:
            refs.append(snapshot(words))
        elif 0 <= cmd < REMOVE:
            words.append(cmd)
        elif REMOVE <= cmd < QUERY:
            words.remove(cmd - REMOVE)
    got = run_trace(executable, commands)
    if got != refs:
        raise ValueError("native snapshot mismatch")
    return got


def corpus(executable, path):
    """Replay the optional HR7/HR9 archive, splitting only at RESET boundaries."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != "02c48dec90d839c60e84f0639e0963c9f910346d27840ce0cd0067adadddb930":
        raise ValueError("unexpected HR7 corpus")
    commands, refs = [], []
    events = queries = 0
    with gzip.open(path, "rt") as source:
        for line in source:
            row = json.loads(line)
            trace = row["events"]
            if len(commands) + len(trace) + 2 > 12000:
                if verify(executable, commands) != refs:
                    raise ValueError("archived reference mismatch")
                commands, refs = [], []
            commands.append(("A", RESET))
            commands.extend(("A", x) for x in trace)
            commands.append(("A", QUERY))
            refs.append(row["expected"])
            events += len(trace)
            queries += 1
    if verify(executable, commands) != refs or (queries, events) != (3209, 1061170):
        raise ValueError("incomplete or mismatched archive")
    print(f"HR101_CORPUS_PASS queries={queries} events={events}")


def main(executable):
    rows = [json.loads(line) for line in (ROOT / "tests/fixtures/hr101.jsonl").read_text().splitlines()]
    commands = [("A", row["command_i64"]) for row in rows]
    recorded = [row["query"] for row in rows if row["query"] is not None]
    if len(rows) != 77 or len(recorded) != 26 or verify(executable, commands) != recorded:
        raise ValueError("HR9 fixture mismatch")

    # Same raw sum and count for {1,3} and {2,2}, different valid removals.
    commands = [("A", 1), ("B", 2), ("A", 3), ("B", 2), ("A", QUERY), ("A", QUERY),
                ("A", REMOVE + 1), ("B", QUERY), ("B", REMOVE + 2), ("A", QUERY),
                ("B", QUERY), ("A", RESET), ("B", QUERY), ("A", QUERY)]
    rng = random.Random(101)
    for stream in ("A", "B"):
        commands.append((stream, RESET))
    # Cover all reachable limbs and counters before reset. Limb 9 is headroom.
    words = [((32 * i + 1) << 23) for i in range(8)] + [0x7f7fffff, 0x7fc00001, 0x7f800000,
                                                       0xff800000, 0x80000000, 0]
    for word in words:
        commands.extend([("A", word), ("B", rng.getrandbits(32))])
    commands.extend([("A", QUERY), ("B", QUERY), ("A", RESET), ("A", QUERY), ("B", QUERY)])
    # Fill the full capacity with duplicate words. Remove without resending the input.
    commands.extend([("A", 1)] * 4096)
    commands.extend([("A", QUERY), ("A", QUERY), ("A", REMOVE + 1), ("A", QUERY), ("B", QUERY)])
    # Different sliding windows, with duplicate words and interleaved removals.
    windows = {"A": [], "B": []}
    commands.extend([("A", RESET), ("B", RESET)])
    for _ in range(256):
        for stream, width in (("A", 7), ("B", 31)):
            window = windows[stream]
            if len(window) == width:
                commands.append((stream, REMOVE + window.pop(0)))
            word = rng.choice([1, 0x80000000, 0x7e800000, 0xfe800000, rng.getrandbits(32)])
            commands.append((stream, word))
            window.append(word)
        commands.extend([("B", QUERY), ("A", QUERY)])
    got = verify(executable, commands)
    print(f"HR101_REPLAY_PASS fixture={len(rows)} queries={len(recorded)} interleaved={len(commands)} snapshots={len(got)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--corpus", type=Path)
    args = parser.parse_args()
    main(args.trace.resolve())
    if args.corpus:
        corpus(args.trace.resolve(), args.corpus)
