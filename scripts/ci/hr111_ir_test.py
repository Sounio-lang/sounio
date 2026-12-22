"""Cross-check backward certificates with forward word semantics."""
import itertools
import json
from pathlib import Path
import random
import subprocess
import sys

from hr111 import analyze, parse, certificate

proofs = []

root = Path(sys.argv[1])
engine = root / "info"
words = (root / "words.tr").read_bytes()
acc = (root / "accumulator.tr").read_bytes()


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def forward(rows, inputs, bits):
    regs = {int(k): v for k, v in inputs.items()}
    for i, (op, dst, a, b) in enumerate(rows):
        x, y = regs.get(a, 0), regs.get(b, 0)
        value = {"add": x+y, "sub": x-y, "bitxor": x^y, "bitand": x & y,
                 "bitor": x | y, "load_imm": 17+i}[op]
        regs[dst] = value % (1 << bits)
    return regs[dst]


def validate(rows, report):
    proofs.append(certificate(report))
    source = str(report["input"])
    for field in ("collision", "collision_without_side"):
        if field in report:
            left, right = report[field]
            check(left.get(source, 0) != right[source], report)
            check(forward(rows, left, 64) == forward(rows, right, 64), report)
    # Check the full word coefficient vector by evaluating basis inputs.
    const = forward(rows, {}, 64)
    for reg in set([report["input"]] + [r for row in rows for r in row[1:] if r >= 0]):
        value = forward(rows, {reg: 1}, 64)
        coefficient = report["coefficients"].get(str(reg), 0)
        expected = const ^ coefficient if report["algebra"] == "xor" else const + coefficient
        check(value == expected % (1 << 64), (rows, report, reg))


for name, end, expected in [
    ("translate", 1, "Conditional"), ("undo", 1, "Conditional"), ("wipe", 1, "Erased"),
    ("mix", 1, "Conditional"), ("mix", 2, "Preserved"), ("restore", 2, "Preserved"),
    ("twice", 1, "Erased"), ("triple", 2, "Preserved"), ("product", 1, "Unknown"),
    ("mixed", 2, "Unknown"), ("translate", 2, "Unknown"),
]:
    report = analyze(engine, words, name, 1, end, 0)
    check(report["classification"] == expected, report)
    if expected != "Unknown":
        validate([r[:4] for r in parse(words)[name][0][2][1:end+1]], report)
    print(json.dumps(report, sort_keys=True))

# Locate the actual accumulator sites structurally, independent of numbering.
rows = parse(acc)["hr9"][0][2]
for kind, flags, expected in [("add", 0, "Conditional"), ("add", 6, "Unknown"),
                              ("index_set", 0, "Unknown")]:
    i = next(i for i, row in enumerate(rows) if row[0] == kind and row[5] == flags)
    report = analyze(engine, acc, "hr9", i, i, rows[i][2])
    check(report["classification"] == expected, report)
    if expected != "Unknown":
        validate([rows[i][:4]], report)
    print(json.dumps(report, sort_keys=True))


def trace(rows):
    lines = ["NV2_IR module fn_count=1",
             f"NV2_IR function fn=0 name=f instr_count={len(rows)} returns_float=0"]
    for i, (op, dst, a, b) in enumerate(rows):
        tag = op if op == "load_imm" else f"binop binop={op}"
        lines.append(f"NV2_IR fn=0 i={i} op={tag} dst={dst} src1={a} src2={b} field_idx=-1 flags=0 fn_id=-1")
    return ("\n".join(lines) + "\n").encode()


rng = random.Random(111)
cases = [[("add", 0, 0, 0)] * 32, [("load_imm", 0, -1, -1)],
         [("sub", 0, 1, 0)], [("bitand", 0, 0, 0)], [("bitor", 0, 0, 0)]]
for ops in (["add", "sub", "load_imm"], ["bitxor", "load_imm"]):
    for _ in range(96):
        seq = []
        for _ in range(rng.randint(1, 8)):
            op = rng.choice(ops)
            a, b = (-1, -1) if op == "load_imm" else (rng.randrange(3), rng.randrange(3))
            seq.append((op, rng.randrange(3), a, b))
        cases.append(seq)
for seq in cases:
    report = analyze(engine, trace(seq), "f", 0, len(seq)-1, 0)
    validate(seq, report)
    # Exhaust all 3-bit inputs. Higher nonzero side coefficients divisible
    # by eight can disappear here, so compare the reduced coefficient model.
    seen = {}
    lost = False
    for y, z in itertools.product(range(8), repeat=2):
        outputs = [forward(seq, {0:x, 1:y, 2:z}, 3) for x in range(8)]
        lost |= len(set(outputs)) != 8
        for x, result in enumerate(outputs):
            seen.setdefault(result, set()).add(x)
    got = "Erased" if lost else "Conditional" if any(len(v)>1 for v in seen.values()) else "Preserved"
    label = report["classification"]
    if label == "Conditional" and all(v % 8 == 0 for k,v in report["coefficients"].items() if k != "0"):
        label = "Preserved"
    check(got == label, (seq, got, report))

check(analyze(engine, trace(cases[0]*2), "f", 0, 63, 0)["classification"] == "Unknown", "limit")
for bad in (words.splitlines(keepends=True)[0], words + words, words.replace(b" i=1 ", b" i=0 ", 1),
            words.replace(b" binop=add", b"", 1), words.replace(b"name=mix ", b"name=wipe ")):
    try:
        analyze(engine, bad, "wipe", 1, 1, 0)
    except ValueError:
        continue
    raise ValueError("accepted malformed or ambiguous trace")
for raw in ("", "1 2 0", "1 97 0 1\n", "1 0 0 0\n"*33):
    (root / "bad").write_text(raw)
    p = subprocess.run([engine, root / "bad"], capture_output=True)
    check(p.returncode == 2 and not p.stdout, "malformed normalized input")
(root / "Certificates.lean").write_text("import SCWordInformation\nopen Sounio.SCWordInformation\n" +
                                         "".join(proofs))
print(f"HR111_IR_PASS real=14 synthetic={len(cases)} exhaustive_inputs={512*len(cases)} rejects=9")
