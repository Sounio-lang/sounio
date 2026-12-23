"""Recompute archived binary32 outputs from live bit multisets, with no lane imports."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import sys

R = 1 << 32
SIGN = R >> 1
INF = 0x7f800000


def check(test, where):
    if not test:
        raise ValueError(where)


def rounded(total):
    # Integer units of 2^-149, round once using quotient parity and full remainder.
    mag = abs(total)
    k = max(0, mag.bit_length() - 24)
    q, r = divmod(mag, 1 << k)
    q += (2*r > 1 << k or (2*r == 1 << k and q % 2))
    return (SIGN if total < 0 else 0) | min(INF, q + (k << 23))


def snapshot(events):
    live = Counter()
    n = 0
    for event in events:
        op, b = divmod(event, R)
        delta = 1 - 2*op
        n += delta
        live[b] += delta
        check(op in (0, 1) and live[b] >= 0 and 0 <= n <= 4096, "invalid history")
    limbs = [0]*10
    counts = [0]*5
    total = 0
    for b, count in live.items():
        mag = b & (SIGN-1)
        if mag > INF:
            counts[0] += count
        elif mag == INF:
            counts[1 + (b >> 31)] += count
        elif b == SIGN:
            counts[3] += count
        else:
            counts[4] += count
            exp, fraction = divmod(mag, 1 << 23)
            scaled = (fraction + (1 << 23 if exp else 0)) << max(0, exp-1)
            weight = -count if b >= SIGN else count
            total += weight * scaled
            i = 0
            while scaled:
                scaled, limb = divmod(scaled, R)
                limbs[i] += weight * limb
                i += 1
    nan, pos, neg, minus, rest = counts
    if nan or (pos and neg):
        bits = 0x7fc00000
    elif pos or neg:
        bits = INF | (SIGN if neg else 0)
    elif minus and not rest:
        bits = SIGN
    else:
        bits = rounded(total)
    return limbs + counts + [bits]


def rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def main(root):
    corpus = root / "hr8/cases.jsonl.gz"
    for stage in ("hr7", "hr9"):
        check((root/stage/corpus.name).read_bytes() == corpus.read_bytes(), stage)
    streams = ["hr7/host", "hr7/fpga", "hr8/l4", "hr8/rtx4000ada", "hr8/routed/fpga"]
    outputs = [rows(root/(name+".jsonl")) for name in streams]
    replay = []
    commands = re.findall(r"^hr9\((\d+)LL,out\);", (root/"hr10.6/hr9_tb.cpp").read_text(), re.M)
    events = []
    for i, cmd in enumerate(map(int, commands)):
        if cmd == 3*R:
            events = []
        elif cmd == 2*R:
            replay.append([["rtl", i], snapshot(events)])
        else:
            events.append(cmd)
    check(len(replay) == 82, "RTL commands")
    count = 0
    identities = set()
    with gzip.open(corpus) as f:
        for i, (line, *records) in enumerate(zip(f, *outputs, strict=True)):
            case = json.loads(line)
            events = case["events"]
            count += len(events)
            key = hashlib.sha256(struct.pack(f"<{len(events)}Q", *events)).hexdigest()
            identities.add(key)
            ref = snapshot(events)
            check((case["sha256"], case["expected"]) == (key, ref), i)
            for name, row in zip(streams, records, strict=True):
                check((row["index"], row["sha256"], row["n"], row["got"]) ==
                      (i, key, len(events), ref), (name, i))
            replay.append([[i, key], ref])
    check(len(outputs[0]) == 3209 and count == 1061170, "batch coverage")
    rng = random.Random(9009)
    live = []
    for i in range(1024):
        if len(live) == 64:
            live.pop(0)
            replay.append([["slide-remove", i], snapshot(live)])
        live.append(rng.choice([rng.getrandbits(32), 1, 0x7e800000, 0xfe800000, 0, SIGN]))
        replay.append([["slide-insert", i], snapshot(live)])
    replay.append([["end"], snapshot([])])
    for stage in ("hr9", "hr10.7/test"):
        for run in ("host", "fpga"):
            check(rows(root/stage/(run+".jsonl")) == replay, (stage, run))
    print("batch streams=5 cases=3209 events=", count, "distinct traces=", len(identities))
    print("persistent streams=4 queries=", len(replay), "words per run=", len(replay)*16)
    print("HR_C1_F32_PASS")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
