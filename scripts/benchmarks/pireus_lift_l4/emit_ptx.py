"""Emit an sm_89 PTX witness for the fixed symmetric Q16 Round-2 schedule."""
import argparse
from pathlib import Path

SLOTS = (6, 4, 5, 7)
SIGNS = (-1, 1, -1, 1)
SEED = tuple(i - (7 if i in (4, 5) else 8) for i in range(16))
A = tuple(SEED[i] + s * SEED[i ^ 9] for i, s in zip(SLOTS, SIGNS))
B = tuple(SEED[i] - s * SEED[i ^ 9] for i, s in zip(SLOTS, SIGNS))
COEFS = ((-32768, 52429), (-43691, 60495))
PLANS = (((0, 1), (2, 3)), ((0, 2), (1, 3)))
LIMIT_TWICE = 1 << 56
ABI_WORDS = 6


def emit_entry(inverse, cross=False, cross_before=False, *, schedule=None):
    label = "rev" if inverse else "fwd"
    out = []
    def ins(*lines):
        out.extend("    " + s for s in lines)
    def mark(name):
        out.append(label + "_" + name + ":")
    out.extend([
        f".visible .entry lift_{label}(",
        "    .param .u64 out_ptr, .param .u64 in_ptr, .param .u64 trace_ptr,",
        "    .param .u32 nsteps, .param .u32 nchains",
        ")", "{",
    ])
    ins(".reg .pred %p, %odd, %neg, %bad, %trace, %different;",
        ".reg .b32 %block, %size, %lane, %idx, %t, %n, %nc, %u32, %e32, %status;",
        ".reg .b64 %out, %in, %tracep, %trace_at, %row, %addr, %got;",
        ".reg .b64 %a0, %a1, %a2, %a3, %b0, %u, %eta;",
        ".reg .b64 %mag, %whole, %rem, %q, %qn, %delta, %sum, %diff, %abs, %par;",
        ".reg .b64 %h0, %h1, %h2, %h3, %h4, %h5, %h6, %h7;",
        "ld.param.u64 %out, [out_ptr];", "ld.param.u64 %in, [in_ptr];",
        "ld.param.u64 %tracep, [trace_ptr];",
        "ld.param.u32 %n, [nsteps];", "ld.param.u32 %nc, [nchains];",
        "mov.u32 %block, %ctaid.x;", "mov.u32 %size, %ntid.x;", "mov.u32 %lane, %tid.x;",
        "mad.lo.u32 %idx, %block, %size, %lane;",
        "setp.ge.u32 %p, %idx, %nc;", "@%p ret;",
        "setp.ne.u64 %trace, %tracep, 0;",
        f"mul.wide.u32 %row, %idx, {ABI_WORDS*8};", "add.u64 %out, %out, %row;",
        "mov.u32 %status, 0;")
    if schedule:
        schedule.setup(ins)
    if inverse:
        ins("add.u64 %in, %in, %row;")
        for i in range(4):
            ins(f"ld.global.s64 %a{i}, [%in+{8*i}];")
        ins("ld.global.s64 %b0, [%in+32];", "mov.u32 %t, %n;")
    else:
        for i,v in enumerate(schedule.initial if schedule else A):
            ins(f"mov.s64 %a{i}, {v};")
        ins(f"mov.s64 %b0, {B[0]};","mov.u32 %t, 0;")
    mark("loop")
    if inverse:
        ins("setp.eq.u32 %p, %t, 0;", "@%p bra rev_done;", "sub.u32 %t, %t, 1;")
    else:
        ins("setp.ge.u32 %p, %t, %n;", "@%p bra fwd_done;")
    if schedule:
        schedule.drive(ins)
    else:
        ins("and.b32 %u32, %t, 1;", "setp.ne.u32 %odd, %u32, 0;",
            "mul.lo.u32 %u32, %t, 5;", "and.b32 %u32, %u32, 7;",
            "cvt.u64.u32 %u, %u32;", "shl.b64 %u, %u, 1;", "sub.s64 %u, %u, 6;",
            "mul.lo.u32 %e32, %t, 3;", "and.b32 %e32, %e32, 15;",
            "cvt.u64.u32 %eta, %e32;", "shl.b64 %eta, %eta, 1;", "sub.s64 %eta, %eta, 14;")

    def trace_physical(compare):
        ins("mul.wide.u32 %trace_at, %t, 128;", "add.u64 %trace_at, %tracep, %trace_at;")
        if compare:
            ins("setp.eq.u32 %different, 0, 1;")
        for ax, (i, sign) in enumerate(zip(SLOTS, SIGNS)):
            j = i ^ 9
            b = "%b0" if ax == 0 else str(B[ax])
            ins(f"add.s64 %sum, %a{ax}, {b};", f"sub.s64 %diff, %a{ax}, {b};",
                f"shr.s64 %h{2*ax}, %sum, 1;", f"shr.s64 %h{2*ax+1}, %diff, 1;")
            if sign < 0:
                ins(f"neg.s64 %h{2*ax+1}, %h{2*ax+1};")
            for p, reg in ((i,2*ax),(j,2*ax+1)):
                if compare:
                    ins(f"ld.global.s64 %got, [%trace_at+{8*p}];",
                        f"setp.ne.s64 %p, %h{reg}, %got;", "or.pred %different, %different, %p;")
                else:
                    ins(f"st.global.s64 [%trace_at+{8*p}], %h{reg};")
        if compare:
            ins("@%different bra rev_mismatch;")
        else:
            used = set(SLOTS) | {i^9 for i in SLOTS}
            for i,v in enumerate(SEED):
                if i not in used:
                    ins(f"mov.s64 %got, {v};",f"st.global.s64 [%trace_at+{8*i}], %got;")
    if inverse:
        ins("@!%trace bra rev_map;")
        trace_physical(True)
        mark("map")
    else:
        ins("add.s64 %a0, %a0, %eta;", "add.s64 %b0, %b0, %u;")

    def shear(dst, src, coefficient):
        v = f"%a{src}"
        magnitude = abs(coefficient)
        predicate = "lt" if coefficient > 0 else "ge"
        op = "sub" if inverse else "add"
        if schedule:
            schedule.shear(ins, dst, src, coefficient, inverse)
            return
        ins(f"abs.s64 %mag, {v};", "shr.u64 %whole, %mag, 17;",
            "and.b64 %rem, %mag, 131071;",
            f"mul.lo.u64 %whole, %whole, {magnitude};",
            f"mul.lo.u64 %rem, %rem, {magnitude};",
            "add.u64 %rem, %rem, 65536;", "shr.u64 %q, %rem, 17;",
            "add.u64 %q, %q, %whole;", "shl.b64 %q, %q, 1;", "neg.s64 %qn, %q;",
            f"setp.{predicate}.s64 %neg, {v}, 0;", "selp.b64 %delta, %qn, %q, %neg;",
            f"{op}.s64 %a{dst}, %a{dst}, %delta;")

    def cross_shear(i, j, dst):
        # Signed residues exactly match Sounio i64 %. [e3,e10,e6]=2*e15
        # and gamma=16 give 2*round(product/4096), ties away from zero.
        for ax, lane in ((i, "%h0"), (j, "%h1")):
            ins(f"abs.s64 %mag, %a{ax};", "and.b64 %q, %mag, 255;",
                "neg.s64 %qn, %q;", f"setp.lt.s64 %neg, %a{ax}, 0;",
                f"selp.b64 {lane}, %qn, %q, %neg;")
        op = "sub" if inverse else "add"
        ins("mul.lo.s64 %rem, %h0, %h1;", "abs.s64 %mag, %rem;")
        if schedule:
            schedule.cross(ins)
        else:
            ins("add.u64 %mag, %mag, 2048;", "shr.u64 %q, %mag, 12;")
        ins("shl.b64 %q, %q, 1;", "neg.s64 %qn, %q;",
            "setp.lt.s64 %neg, %rem, 0;", "selp.b64 %delta, %qn, %q, %neg;",
            f"{op}.s64 %a{dst}, %a{dst}, %delta;")

    ins(f"@%odd bra {label}_crossed;")
    for plan_idx, plan in enumerate(PLANS):
        if plan_idx:
            mark("crossed")
        pair_specs = tuple(zip(plan, schedule.coefficients(plan_idx) if schedule else COEFS))
        if cross_before and not inverse:
            cross_shear(*plan[0], plan[1][0])
        for order, ((i, j), (alpha, beta)) in enumerate(reversed(pair_specs) if inverse else pair_specs):
            if order == 1 and cross:
                cross_shear(*plan[0], plan[1][0])
            shear(i, j, alpha)
            shear(j, i, beta)
            shear(i, j, alpha)
        if cross_before and inverse:
            cross_shear(*plan[0], plan[1][0])
        if not plan_idx:
            ins(f"bra {label}_guard;")
    mark("guard")
    if inverse:
        ins("sub.s64 %a0, %a0, %eta;", "sub.s64 %b0, %b0, %u;")
    # Same physical output bound and parity condition as the CPU kernel.
    ins("setp.eq.u32 %bad, 0, 1;")
    for i,b in enumerate(("%b0", *map(str,B[1:]))):
        # PTX add accepts negative immediates, but the canonical sub immediate
        # for a constant b is emitted as add of -b.
        sub = (f"sub.s64 %diff, %a{i}, {b};" if i == 0
               else f"add.s64 %diff, %a{i}, {-B[i]};")
        ins(f"add.s64 %sum, %a{i}, {b};", sub,
            "and.b64 %par, %sum, 1;", "setp.ne.u64 %p, %par, 0;", "or.pred %bad, %bad, %p;",
            "abs.s64 %abs, %sum;", f"setp.gt.u64 %p, %abs, {LIMIT_TWICE};", "or.pred %bad, %bad, %p;",
            "abs.s64 %abs, %diff;", f"setp.gt.u64 %p, %abs, {LIMIT_TWICE};", "or.pred %bad, %bad, %p;")
    ins(f"@%bad bra {label}_invalid;")
    if not inverse:
        ins("@!%trace bra fwd_increment;")
        trace_physical(False)
        mark("increment")
        ins("add.u32 %t, %t, 1;")
    ins(f"bra {label}_loop;")
    mark("invalid")
    ins("mov.u32 %status, 1;", f"bra {label}_done;")
    if inverse:
        mark("mismatch")
        ins("mov.u32 %status, 2;")
    mark("done")
    for i in range(4):
        ins(f"st.global.s64 [%out+{8*i}], %a{i};")
    ins("st.global.s64 [%out+32], %b0;", "cvt.u64.u32 %got, %status;",
        "st.global.u64 [%out+40], %got;", "ret;")
    out.append("}")
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    placement = parser.add_mutually_exclusive_group()
    placement.add_argument("--cross", action="store_true", help="insert the associator between planes")
    placement.add_argument("--cross-before", action="store_true", help="insert the associator before both planes")
    args = parser.parse_args()
    ptx = ".version 7.8\n.target sm_89\n.address_size 64\n\n"
    ptx += emit_entry(False, args.cross, args.cross_before) + "\n\n" + emit_entry(True, args.cross, args.cross_before) + "\n"
    args.output.write_text(ptx)
