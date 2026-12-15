"""D with a live 2/32 cross-shear. Use mixed_cpu.py to make oracle.json."""
import hashlib
import json
from pathlib import Path
from statistics import median

from emit_ptx import A, B, emit_entry
from run_l4 import Cuda, OUT_ROW, U64


class Schedule:
    def __init__(self, initial, mode):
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


def run(g, panel, initial, expected):
    fwd, rev = [g.alloc(4000 * OUT_ROW.size) for _ in range(2)]
    origin = OUT_ROW.pack(*initial, B[0], 0)
    def pair(mode, n, steps):
        name = panel + mode
        f = g.timed(name+"lift_fwd", fwd, U64(0), U64(0), steps, n)
        r = g.timed(name+"lift_rev", rev, fwd, U64(0), steps, n)
        assert g.read(rev, 0, n*48) == origin*n
        return (f, r), g.read(fwd, 0, n*48)

    modes = ["q20", "mixed"]
    for mode in modes + ["unguarded"]:
        code = Schedule(initial, mode).emit()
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
            for m in modes[::1 if rep%2==0 else -1]:
                times, raw = pair(m,n,steps)
                assert raw == want
                if rep>=2:
                    samples[m].append(times)
        for m, rows in samples.items():
            print("RATE",panel,n,m,*[round(1000/median(x),3) for x in zip(*rows)],flush=True)
        print("TIMES",json.dumps(samples),flush=True)


if __name__=="__main__":
    ref=json.loads(Path("oracle.json").read_text())
    with Cuda() as gpu:
        print(gpu.device,flush=True)
        for label,initial,expected in zip(["normal","stress"],[A,ref["stress"]],ref["out"]):
            run(gpu,label,initial,expected)
    print("MIXED_PASS")
