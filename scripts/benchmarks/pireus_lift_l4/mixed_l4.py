"""D with a live 2/32 cross-shear. Use mixed_cpu.py to make oracle.json."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

from emit_ptx import A, B, emit_entry
from run_l4 import Cuda, OUT_ROW, U64


COEFFICIENTS = {524288: "half", 838861: "four_fifths",
                699051: "two_thirds", 967916: "twelve_thirteenths"}


def read_blocks(path):
    blocks = {}
    for block in path.read_text().split("// D_LIFT ")[1:]:
        name, body = block.split("\n", 1)
        assert name not in blocks and body.strip().endswith("}")
        blocks[name] = body.strip()
    assert set(blocks) == {m + "_" + c for m in ("pure", "mixed") for c in COEFFICIENTS.values()}
    return blocks


class Schedule:
    def __init__(self, initial, mode, device_ptx=None):
        self.device_ptx = device_ptx
        self.initial = initial
        self.mode = mode
        assert initial[0] & 1 and initial[3] & 1  # even increments preserve both

    @staticmethod
    def setup(ins):
        ins(".reg .b64 %rng, %mix, %seed64, %factor;",
            ".reg .b32 %seedoff;",
            "and.b32 %seedoff, %idx, 255;",
            "add.u32 %seedoff, %seedoff, 768;",
            "mul.wide.u32 %seed64, %seedoff, 1000000;")

    @staticmethod
    def drive(ins):
        ins("and.b32 %u32, %t, 1;", "setp.ne.u32 %odd, %u32, 0;",
            "cvt.u64.u32 %rng, %t;", "add.u64 %rng, %rng, 1;",
            "add.u64 %rng, %rng, %seed64;", "shr.u32 %block, %seedoff, 5;",
            "mul.wide.u32 %mix, %block, 288000000;", "add.u64 %rng, %rng, %mix;",
            "div.u32 %block, %t, 1000000;", "mul.wide.u32 %mix, %block, 31000000;",
            "add.u64 %rng, %rng, %mix;", "mul.lo.u64 %rng, %rng, 0x9e3779b97f4a7c15;")
        for shift, mult in [(30, "0xbf58476d1ce4e5b9"), (27, "0x94d049bb133111eb"), (31, None)]:
            ins(f"shr.u64 %mix, %rng, {shift};", "xor.b64 %rng, %rng, %mix;")
            if mult:
                ins(f"mul.lo.u64 %rng, %rng, {mult};")
        ins("and.b64 %u, %rng, 7;", "shl.b64 %u, %u, 1;", "sub.s64 %u, %u, 6;",
            "shr.u64 %eta, %rng, 3;", "and.b64 %eta, %eta, 15;", "shl.b64 %eta, %eta, 1;",
            "sub.s64 %eta, %eta, 14;", "shr.u64 %mix, %rng, 7;", "and.b64 %mix, %mix, 1;",
            "shl.b64 %mix, %mix, 1;", "sub.s64 %eta, %eta, %mix;")

    @staticmethod
    def coefficients(odd):
        return ((-524288, 838861), (-699051, 967916) if odd else (699051, -967916))

    @staticmethod
    def cross(ins):
        ins("mul.lo.u64 %mag, %mag, 2;", "add.u64 %mag, %mag, 65536;", "shr.u64 %q, %mag, 17;")

    def shear(self, ins, dst, src, coefficient, inverse):
        k = abs(coefficient)
        if self.mode in ("native", "pure"):
            key = ("mixed_" if self.mode == "native" else "pure_") + COEFFICIENTS[k]
            op = "sub" if (coefficient < 0) != inverse else "add"
            ins(self.device_ptx[key].replace("%d_src", f"%a{src}"),
                f"{op}.s64 %a{dst}, %a{dst}, %delta;")
            return
        ins(f"abs.s64 %mag, %a{src};")
        # Align Q18 to denominator 2^21 before multiplication. The other two
        # magnitudes are exactly representable with either precision.
        factor = k
        if k in (838861, 699051) and self.mode != "q20":
            k18, bound = {838861: (209715, 262148), 699051: (174763, 262146)}[k]
            assert src in (0, 3)
            if self.mode == "mixed":
                ins(f"setp.le.u64 %p, %mag, {bound};",
                    f"selp.b64 %factor, {4*k18}, {k}, %p;")
                factor = "%factor"
            else:
                assert self.mode == "unguarded"
                factor = 4*k18
        pred = "lt" if coefficient > 0 else "ge"
        op = "sub" if inverse else "add"
        ins("shr.u64 %whole, %mag, 21;", "and.b64 %rem, %mag, 2097151;",
            f"mul.lo.u64 %whole, %whole, {factor};", f"mul.lo.u64 %rem, %rem, {factor};",
            "add.u64 %rem, %rem, 1048576;", "shr.u64 %q, %rem, 21;",
            "add.u64 %q, %q, %whole;", "shl.b64 %q, %q, 1;", "neg.s64 %qn, %q;",
            f"setp.{pred}.s64 %neg, %a{src}, 0;", "selp.b64 %delta, %qn, %q, %neg;",
            f"{op}.s64 %a{dst}, %a{dst}, %delta;")

    def emit(self):
        head = ".version 7.8\n.target sm_89\n.address_size 64\n"
        return (head + "\n".join(emit_entry(inv, cross_before=True, schedule=self)
                                  for inv in (False, True)) + "\n").encode()


def check_increments(g, device_ptx):
    # Include the even 2/3 witness and high words absent from both panels.
    values = [sign * (base + offset) for sign in (-1, 1)
              for base in (0, 262144, 262147, 262149, 1 << 32, 1 << 55, 1 << 56)
              for offset in range(-3, 4)]
    lines = [".version 7.8", ".target sm_89", ".address_size 64",
             ".visible .entry lift_rev() { ret; }",
             ".visible .entry lift_fwd(.param .u64 out_ptr) {",
             ".reg .b64 ptr, %d_src, %delta;", ".reg .pred skip;", ".reg .b32 lane;",
             "mov.u32 lane, %tid.x;", "setp.ne.u32 skip, lane, 0;", "@skip ret;", "ld.param.u64 ptr, [out_ptr];"]
    expected = []
    for x in values:
        lines.append(f"mov.s64 %d_src, {x};")
        for k, name in COEFFICIENTS.items():
            lines.extend([device_ptx["mixed_" + name],
                          f"st.global.s64 [ptr+{8*len(expected)}], %delta;"])
            expected.append((-2 if x < 0 else 2) * ((abs(x)*k + (1 << 20)) >> 21))
    lines.append("ret; }")
    g.load("\n".join(lines).encode(), "probe")
    out = g.alloc(8*len(expected))
    g.timed("probelift_fwd", out, U64(0), U64(0), 1, 1)
    assert g.read(out, 0, 8*len(expected)) == b"".join(
        x.to_bytes(8, "little", signed=True) for x in expected)
    print("INCREMENTS_PASS", len(expected), flush=True)


def run(g, panel, initial, expected, device_ptx):
    fwd, rev = [g.alloc(4000 * OUT_ROW.size) for _ in range(2)]
    origin = OUT_ROW.pack(*initial, B[0], 0)
    def pair(mode, n, steps):
        name = panel + mode
        f = g.timed(name+"lift_fwd", fwd, U64(0), U64(0), steps, n)
        r = g.timed(name+"lift_rev", rev, fwd, U64(0), steps, n)
        assert g.read(rev, 0, n*48) == origin*n
        return (f, r), g.read(fwd, 0, n*48)

    modes = ["q20", "native", "pure"] if device_ptx else ["q20", "mixed"]
    for mode in modes + ["unguarded"]:
        code = Schedule(initial, mode, device_ptx).emit()
        g.load(code, panel+mode)
        print(panel, mode, hashlib.sha256(code).hexdigest(), flush=True)
    for j, steps in enumerate([1, 250, 4000, 1000000, 10000000]):
        want = b"".join(OUT_ROW.pack(*row[j]) for row in expected)
        for mode in modes:
            _, raw = pair(mode, 256, steps)
            assert raw == want, (panel, mode, steps)
        if steps == 1:
            _, raw = pair("unguarded", 256, steps)
            diff = sum(x != y for x,y in zip(OUT_ROW.iter_unpack(raw), OUT_ROW.iter_unpack(want)))
            assert bool(diff) == (panel=="stress")
            print("unguarded_mismatches", diff)
        print("PASS", panel, steps, hashlib.sha256(want).hexdigest(), flush=True)
    for n, steps, j in [(250,4000,2),(4000,250,1)]:
        want = b"".join(OUT_ROW.pack(*expected[i%256][j]) for i in range(n))
        samples = {m: [] for m in modes}
        for rep in range(23):
            start = rep % len(modes)
            for m in modes[start:] + modes[:start]:
                times, raw = pair(m,n,steps)
                assert raw == want
                if rep>=2:
                    samples[m].append(times)
        for m, rows in samples.items():
            print("RATE",panel,n,m,*[round(1000/median(x),3) for x in zip(*rows)],flush=True)
        print("TIMES",json.dumps(samples),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, help="Madaros --emit-pireus-d-ptx output")
    args = parser.parse_args()
    device_ptx = read_blocks(args.native) if args.native else None
    ref=json.loads(Path("oracle.json").read_text())
    with Cuda() as gpu:
        print(gpu.device,flush=True)
        if device_ptx:
            check_increments(gpu, device_ptx)
        for label,initial,expected in zip(["normal","stress"],[A,ref["stress"]],ref["out"]):
            run(gpu,label,initial,expected,device_ptx)
    print("MIXED_PASS")
