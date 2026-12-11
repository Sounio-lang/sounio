#!/usr/bin/env python3
"""Emit sm_89 PTX kernels for Box-Kite 3-Timescale Continuum Memory SSM.

Canonical schedule:
  - Tier 0 (base core): b0 += 2 * drive (exact 0-bit cross-channel leak)
  - Tier 1 (medium session, a1=1, b1=3, k1=1, m1=1): elliptic SL(2, Z) lift
  - Box-Kite associator cross-shear Tier 0+1 -> Tier 2:
      sig = ((g0 % 256) * (u1 % 256) - s0 * (v1 % 256)) >> 3
  - Tier 2 (fast TTT, a2=0, b2=2, k2=1, m2=2): elliptic SL(2, Z) lift

Per-chain 6 x i64 state ABI (48 bytes): [u0, u1, u2, u3, g0, status]
Ring buffer ABI per step (24 bytes):    [drive, eta1, eta2]
"""
import argparse
from pathlib import Path

SLOTS = (6, 4, 5, 7)
SIGNS = (-1, 1, -1, 1)
SEED = [i - (7 if i in (4, 5) else 8) for i in range(16)]


def _extract_seed_ug():
    u, g = [], []
    for ax, (i, s) in enumerate(zip(SLOTS, SIGNS)):
        j = i ^ 9
        a_tw = SEED[i] + s * SEED[j]
        b_tw = SEED[i] - s * SEED[j]
        p = b_tw & 1
        g.append((b_tw - p) // 2)
        u.append((a_tw - p) // 2)
    return u, g


SEED_U, SEED_G = _extract_seed_ug()
STATIC_S0 = (SEED_G[1] + SEED_G[2] + SEED_G[3])
# Truncated signed mod 256 of static g1 + g2 + g3:
STATIC_S0_MOD256 = STATIC_S0 % 256 if STATIC_S0 >= 0 else -((-STATIC_S0) % 256)
LIMIT = 1 << 54
ABI_WORDS = 6


def _emit_trunc_rem256(ins, dst_reg, src_reg):
    ins(
        f"abs.s64 %mag, {src_reg};",
        "and.b64 %q, %mag, 255;",
        "neg.s64 %qn, %q;",
        f"setp.lt.s64 %neg, {src_reg}, 0;",
        f"selp.b64 {dst_reg}, %qn, %q, %neg;",
    )


def _emit_load_inputs(ins, ring_reg, t_reg, drv_reg, e1_reg, e2_reg, p_ring_pred, label):
    ins(
        f"@!{p_ring_pred} bra {label}_det_in;",
        f"and.b32 %r32, {t_reg}, 255;",
        "mul.wide.u32 %roff, %r32, 24;",
        f"add.u64 %rptr, {ring_reg}, %roff;",
        f"ld.global.s64 {drv_reg}, [%rptr+0];",
        f"ld.global.s64 {e1_reg}, [%rptr+8];",
        f"ld.global.s64 {e2_reg}, [%rptr+16];",
        f"bra {label}_in_ready;",
        f"{label}_det_in:",
        f"mul.lo.u32 %r32, {t_reg}, 5;",
        "and.b32 %r32, %r32, 7;",
        "cvt.u64.u32 %drv, %r32;",
        f"sub.s64 {drv_reg}, %drv, 3;",
        f"mul.lo.u32 %r32, {t_reg}, 3;",
        "and.b32 %r32, %r32, 7;",
        "cvt.u64.u32 %e1, %r32;",
        f"sub.s64 {e1_reg}, %e1, 3;",
        f"mul.lo.u32 %r32, {t_reg}, 7;",
        "and.b32 %r32, %r32, 15;",
        "cvt.u64.u32 %e2, %r32;",
        f"sub.s64 {e2_reg}, %e2, 7;",
        f"{label}_in_ready:",
    )


def _emit_assoc_shear(ins, sig_reg, g0_reg, u1_reg, v1_reg):
    _emit_trunc_rem256(ins, "%rg0", g0_reg)
    _emit_trunc_rem256(ins, "%ru1", u1_reg)
    _emit_trunc_rem256(ins, "%rv1", v1_reg)
    ins(
        "mul.lo.s64 %p0, %rg0, %ru1;",
        f"mul.lo.s64 %p1, %rv1, {STATIC_S0_MOD256};",
        "sub.s64 %raw, %p0, %p1;",
        f"shr.s64 {sig_reg}, %raw, 3;",
    )


def emit_cms_fwd():
    out = [
        ".visible .entry cms_fwd(",
        "    .param .u64 out_ptr, .param .u64 in_ptr, .param .u64 ring_ptr,",
        "    .param .u32 nsteps, .param .u32 nchains",
        ")",
        "{",
    ]
    def ins(*lines):
        out.extend("    " + s for s in lines)

    ins(
        ".reg .pred %p, %neg, %bad, %has_ring, %has_in;",
        ".reg .b32 %block, %size, %lane, %idx, %t, %end_t, %n, %nc, %start, %r32, %status;",
        ".reg .b64 %out, %in, %ring, %row, %roff, %rptr;",
        ".reg .b64 %u0, %u1, %u2, %u3, %g0, %drv, %e1, %e2;",
        ".reg .b64 %mag, %q, %qn, %rg0, %ru1, %rv1, %p0, %p1, %raw, %sig, %abs;",
        "ld.param.u64 %out, [out_ptr];",
        "ld.param.u64 %in, [in_ptr];",
        "ld.param.u64 %ring, [ring_ptr];",
        "ld.param.u32 %n, [nsteps];",
        "ld.param.u32 %nc, [nchains];",
        "mov.u32 %block, %ctaid.x;",
        "mov.u32 %size, %ntid.x;",
        "mov.u32 %lane, %tid.x;",
        "mad.lo.u32 %idx, %block, %size, %lane;",
        "setp.ge.u32 %p, %idx, %nc;",
        "@%p ret;",
        f"mul.wide.u32 %row, %idx, {ABI_WORDS * 8};",
        "add.u64 %out, %out, %row;",
        "setp.ne.u64 %has_ring, %ring, 0;",
        "setp.ne.u64 %has_in, %in, 0;",
        "mov.u32 %status, 0;",
        "@!%has_in bra fwd_use_seed;",
        "add.u64 %in, %in, %row;",
        "ld.global.s64 %u0, [%in+0];",
        "ld.global.s64 %u1, [%in+8];",
        "ld.global.s64 %u2, [%in+16];",
        "ld.global.s64 %u3, [%in+24];",
        "ld.global.s64 %g0, [%in+32];",
        "ld.global.s64 %p0, [%in+40];",
        "cvt.u32.u64 %start, %p0;",
        "bra fwd_init_done;",
        "fwd_use_seed:",
        f"mov.s64 %u0, {SEED_U[0]};",
        f"mov.s64 %u1, {SEED_U[1]};",
        f"mov.s64 %u2, {SEED_U[2]};",
        f"mov.s64 %u3, {SEED_U[3]};",
        f"mov.s64 %g0, {SEED_G[0]};",
        "mov.u32 %start, 0;",
        "fwd_init_done:",
        "mov.u32 %t, %start;",
        "add.u32 %end_t, %start, %n;",
        "fwd_loop:",
        "setp.ge.u32 %p, %t, %end_t;",
        "@%p bra fwd_done;",
    )
    _emit_load_inputs(ins, "%ring", "%t", "%drv", "%e1", "%e2", "%has_ring", "fwd")
    ins(
        "add.s64 %g0, %g0, %drv;",
        "add.s64 %u1, %u1, %e1;",
        "add.s64 %u1, %u1, %u3;",
        "sub.s64 %u3, %u3, %u1;",
    )
    _emit_assoc_shear(ins, "%sig", "%g0", "%u1", "%u3")
    ins(
        "add.s64 %u0, %u0, %e2;",
        "add.s64 %u0, %u0, %sig;",
        "add.s64 %u0, %u0, %u2;",
        "shl.b64 %p0, %u0, 1;",
        "sub.s64 %u2, %u2, %p0;",
        "setp.eq.u32 %bad, 0, 1;",
    )
    for reg in ("%g0", "%u1", "%u3", "%u0", "%u2"):
        ins(f"abs.s64 %abs, {reg};", f"setp.gt.u64 %p, %abs, {LIMIT};", "or.pred %bad, %bad, %p;")
    ins(
        "@%bad bra fwd_invalid;",
        "add.u32 %t, %t, 1;",
        "bra fwd_loop;",
        "fwd_invalid:",
        "mov.u32 %status, 1;",
        "fwd_done:",
        "st.global.s64 [%out+0], %u0;",
        "st.global.s64 [%out+8], %u1;",
        "st.global.s64 [%out+16], %u2;",
        "st.global.s64 [%out+24], %u3;",
        "st.global.s64 [%out+32], %g0;",
        "cvt.u64.u32 %p0, %status;",
        "st.global.s64 [%out+40], %p0;",
        "ret;",
        "}",
    )
    return "\n".join(out)


def emit_cms_rollback_tier2():
    """Surgical Tier-2-only OOD rollback kernel:
    Keeps live Tier 0 (g0) and Tier 1 (u1, u3) 100% intact, unwinds Tier 2 (u0, u2)
    backward across [start_step, start_step + nsteps) via local register shadow (sg0, su1, sv1),
    then replays ONLY Tier 2 forward with eta2 = 0.
    """
    out = [
        ".visible .entry cms_rollback_tier2(",
        "    .param .u64 out_ptr, .param .u64 in_ptr, .param .u64 ring_ptr,",
        "    .param .u32 nsteps, .param .u32 nchains",
        ")",
        "{",
    ]
    def ins(*lines):
        out.extend("    " + s for s in lines)

    ins(
        ".reg .pred %p, %neg, %has_ring;",
        ".reg .b32 %block, %size, %lane, %idx, %t, %end_t, %n, %nc, %start, %r32;",
        ".reg .b64 %out, %in, %ring, %row, %roff, %rptr;",
        ".reg .b64 %u0, %u1, %u2, %u3, %g0, %sg0, %su1, %sv1, %drv, %e1, %e2;",
        ".reg .b64 %mag, %q, %qn, %rg0, %ru1, %rv1, %p0, %p1, %raw, %sig;",
        "ld.param.u64 %out, [out_ptr];",
        "ld.param.u64 %in, [in_ptr];",
        "ld.param.u64 %ring, [ring_ptr];",
        "ld.param.u32 %n, [nsteps];",
        "ld.param.u32 %nc, [nchains];",
        "mov.u32 %block, %ctaid.x;",
        "mov.u32 %size, %ntid.x;",
        "mov.u32 %lane, %tid.x;",
        "mad.lo.u32 %idx, %block, %size, %lane;",
        "setp.ge.u32 %p, %idx, %nc;",
        "@%p ret;",
        f"mul.wide.u32 %row, %idx, {ABI_WORDS * 8};",
        "add.u64 %out, %out, %row;",
        "add.u64 %in, %in, %row;",
        "setp.ne.u64 %has_ring, %ring, 0;",
        "ld.global.s64 %u0, [%in+0];",
        "ld.global.s64 %u1, [%in+8];",
        "ld.global.s64 %u2, [%in+16];",
        "ld.global.s64 %u3, [%in+24];",
        "ld.global.s64 %g0, [%in+32];",
        "ld.global.s64 %p0, [%in+40];",
        "cvt.u32.u64 %start, %p0;",
        "mov.s64 %sg0, %g0;",
        "mov.s64 %su1, %u1;",
        "mov.s64 %sv1, %u3;",
        "add.u32 %end_t, %start, %n;",
        "mov.u32 %t, %end_t;",
        "rb_rev_loop:",
        "setp.le.u32 %p, %t, %start;",
        "@%p bra rb_fwd_init;",
        "sub.u32 %t, %t, 1;",
    )
    _emit_load_inputs(ins, "%ring", "%t", "%drv", "%e1", "%e2", "%has_ring", "rb_rev")
    _emit_assoc_shear(ins, "%sig", "%sg0", "%su1", "%sv1")
    ins(
        "shl.b64 %p0, %u0, 1;",
        "add.s64 %u2, %u2, %p0;",
        "sub.s64 %u0, %u0, %u2;",
        "sub.s64 %u0, %u0, %e2;",
        "sub.s64 %u0, %u0, %sig;",
        "add.s64 %sv1, %sv1, %su1;",
        "sub.s64 %su1, %su1, %sv1;",
        "sub.s64 %su1, %su1, %e1;",
        "sub.s64 %sg0, %sg0, %drv;",
        "bra rb_rev_loop;",
        "rb_fwd_init:",
        "mov.u32 %t, %start;",
        "rb_fwd_loop:",
        "setp.ge.u32 %p, %t, %end_t;",
        "@%p bra rb_done;",
    )
    _emit_load_inputs(ins, "%ring", "%t", "%drv", "%e1", "%e2", "%has_ring", "rb_fwd")
    ins(
        "add.s64 %sg0, %sg0, %drv;",
        "add.s64 %su1, %su1, %e1;",
        "add.s64 %su1, %su1, %sv1;",
        "sub.s64 %sv1, %sv1, %su1;",
    )
    _emit_assoc_shear(ins, "%sig", "%sg0", "%su1", "%sv1")
    ins(
        "add.s64 %u0, %u0, %sig;",
        "add.s64 %u0, %u0, %u2;",
        "shl.b64 %p0, %u0, 1;",
        "sub.s64 %u2, %u2, %p0;",
        "add.u32 %t, %t, 1;",
        "bra rb_fwd_loop;",
        "rb_done:",
        "st.global.s64 [%out+0], %u0;",
        "st.global.s64 [%out+8], %u1;",
        "st.global.s64 [%out+16], %u2;",
        "st.global.s64 [%out+24], %u3;",
        "st.global.s64 [%out+32], %g0;",
        "mov.s64 %p0, 0;",
        "st.global.s64 [%out+40], %p0;",
        "ret;",
        "}",
    )
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    ptx = ".version 7.8\n.target sm_89\n.address_size 64\n\n"
    ptx += emit_cms_fwd() + "\n\n" + emit_cms_rollback_tier2() + "\n"
    args.output.write_text(ptx)
    print(f"Wrote {args.output} ({len(ptx)} bytes)")
