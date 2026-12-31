"""Frame a Madaros NV2 trace slice for the Sounio information analyzer."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

HEADER = re.compile(r"NV2_IR function fn=(\d+) name=(\S+) instr_count=(\d+) returns_float=(-?\d+)")
ROW = re.compile(
    r"NV2_IR fn=(\d+) i=(\d+) op=(\w+)(?: binop=(\w+))?"
    r" dst=(-?\d+) src1=(-?\d+) src2=(-?\d+) field_idx=(-?\d+) flags=(-?\d+) fn_id=(-?\d+)"
    r"(?: alloc_tag=-?\d+ alloc_elems=\d+ unboxed=[01])?"
)


def parse(data):
    lines = iter(data.decode("utf8").splitlines())
    module = re.fullmatch(r"NV2_IR module fn_count=(\d+)", next(lines, ""))
    if not module:
        raise ValueError("expected one filtered NV2_IR module")
    functions = {}
    for fn in range(int(module[1])):
        head = HEADER.fullmatch(next(lines, ""))
        if not head or int(head[1]) != fn:
            raise ValueError(f"missing function {fn}")
        rows = []
        for index in range(int(head[3])):
            m = ROW.fullmatch(next(lines, ""))
            if not m or int(m[1]) != fn or int(m[2]) != index:
                raise ValueError(f"bad trace at fn={fn} i={index}")
            if (m[3] == "binop") != bool(m[4]) or (m[3] == "alloc") != (" alloc_tag=" in m[0]):
                raise ValueError(f"inconsistent opcode at fn={fn} i={index}")
            rows.append((m[4] or m[3], *map(int, m.groups()[4:]), m[3]))
        functions.setdefault(head[2], []).append((fn, int(head[4]), rows))
    if next(lines, None) is not None:
        raise ValueError("trailing records")
    return functions


def analyze(engine, trace, function, first, last, source):
    matches = parse(trace).get(function, [])
    if len(matches) != 1:
        raise ValueError("function missing or ambiguous")
    fn, floating, rows = matches[0]
    if source < 0 or source >= 65536 or not 0 <= first <= last < len(rows):
        raise ValueError("invalid register or interval")
    report = dict(model="word64", trace_sha256=hashlib.sha256(trace).hexdigest(),
                  function=function, fn=fn, first=first, last=last, input=source,
                  output=rows[last][1], classification="Unknown")
    if floating or last - first >= 32:
        return dict(report, reason="return metadata or length outside fragment")
    registers = [source]
    program = []
    for index in range(first, last + 1):
        op, dst, a, b, field, flags, callee, kind = rows[index]
        code = 0
        if flags == 0 and field == callee == -1 and 0 <= dst < 65536:
            if kind == "load_imm" and a == b == -1:
                code, a, b = 4, dst, dst
            elif kind == "binop" and 0 <= a < 65536 and 0 <= b < 65536:
                code = {"add": 1, "sub": 2, "bitxor": 3}.get(op, 0)
                if a == b and op in ("bitand", "bitor"):
                    code = 5
        if not code:
            return dict(report, reason=f"unsupported instruction or metadata at {index}", op=op)
        for reg in (dst, a, b):
            if reg not in registers:
                registers.append(reg)
        program.append(f"{code} {registers.index(dst)} {registers.index(a)} {registers.index(b)}\n")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "slice"
        path.write_text("".join(program))
        answer = subprocess.check_output([engine, path], text=True, timeout=10).strip()
    if answer == "Unknown":
        return dict(report, reason="mixed arithmetic and XOR dependencies")
    label, algebra, *terms = answer.split()
    if label not in ("Preserved", "Erased", "Conditional") or algebra not in ("xor", "affine"):
        raise ValueError("invalid analyzer response")
    coefficients = {}
    for term in terms:
        key, value = map(int, term.split("="))
        coefficients[str(registers[key])] = value
    if str(source) not in coefficients:
        raise ValueError("missing input coefficient")
    # Witnesses vary slice-entry words. All unlisted words are zero and
    # every load immediate is fixed across both executions.
    a = coefficients[str(source)]
    side = {r: w for r, w in coefficients.items() if r != str(source)}
    if label == "Erased":
        report["collision"] = [{}, {str(source): 1 if a == 0 else 1 << 63}]
    else:
        report["retain"] = sorted(map(int, side))
        if label == "Conditional":
            r, b = next(iter(side.items()))
            report["collision_without_side"] = [
                {}, {str(source): b % (1 << 64), r: 1 if algebra == "xor" else (-a) % (1 << 64)}
            ]
    return dict(report, classification=label, algebra=algebra, coefficients=coefficients)


def certificate(report):
    """Lean checks the normalized coefficient claim, never an opaque slice."""
    label = report["classification"]
    if label == "Unknown":
        raise ValueError("no certificate for Unknown")
    source = str(report["input"])
    a = report["coefficients"][source]
    sides = [v for r, v in report["coefficients"].items() if r != source and v]
    if (label == "Conditional" and not sides) or (label == "Preserved" and sides):
        raise ValueError("inconsistent retained inputs")
    lines = []
    if report["algebra"] == "xor":
        if any(b != 1 for b in sides) or a != int(label != "Erased"):
            raise ValueError("inconsistent XOR mask")
        if a:
            lines.append("example (k : W) : Function.Injective (fun x : W => x ^^^ k) := xor_keep k")
            if sides:
                lines.append("example (k : W) : ∃ x y u v : W, x ≠ y ∧ x ^^^ u ^^^ k = y ^^^ v ^^^ k := xor_side k")
        else:
            lines.append("example (k : W) : ¬ Function.Injective (fun _ : W => k) := xor_loss k")
    else:
        a %= 1 << 64
        expr = f"Function.Injective (fun x : W => {a} * x + k)"
        if label == "Erased":
            d = report["collision"][1][source]
            lines.append(f"example (k : W) : ¬ {expr} := affine_loss {a} {d} (by decide) (by decide) k")
        else:
            inv = pow(a, -1, 1 << 64)
            lines.append(f"example (k : W) : {expr} := affine_keep {a} {inv} (by decide) k")
            for b in sides:
                b %= 1 << 64
                lines.append(f"example (k : W) : ∃ x y u v : W, x ≠ y ∧ {a} * x + {b} * u + k = "
                             f"{a} * y + {b} * v + k := affine_side {a} {b} (by decide) k")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("function")
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("source", type=int)
    parser.add_argument("--word64", required=True, action="store_true",
                        help="assume independent word inputs and modular arithmetic")
    parser.add_argument("--lean", type=Path, help="write new Lean obligations for a known result")
    args = parser.parse_args()
    result = analyze(args.engine.resolve(), args.trace.read_bytes(), args.function,
                     args.first, args.last, args.source)
    print(json.dumps(result, sort_keys=True))
    if args.lean and result["classification"] != "Unknown":
        body = certificate(result)
        with args.lean.open("x") as out:
            out.write("import SCWordInformation\nopen Sounio.SCWordInformation\n" + body)
