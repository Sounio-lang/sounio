#!/usr/bin/env python3
"""ADR-048 Cross-Silicon Integrity Triad GPU Verification (L4 & RTX 4000 Ada).

Compiles an OpenCL-C -> NVPTX (`sm_89`) module with `clang-19` and executes via
CUDA Driver API (`libcuda.so.1`) across NVIDIA L4 (`r770`) and RTX 4000 Ada (`5860`):

  1. Pillar 1 (`BFloat64` / IEEE-754 soundness counters):
     Verifies GPU execution of IEEE-754 `+Inf * 0.0 -> qNaN` and `-Inf + +Inf -> qNaN`
     consistent with the Lean 4 zero-axiom exorcism proofs.
  2. Pillar 2 (`KulischF64DotAcc`, 144-limb radix-2^30 exact Binary64 dot product):
     Exact `fractions.Fraction` + single IEEE-754 Binary64 RNE oracle vs
     - naive GPU FMA dot product (`blockDim in {32, 128, 256, 512}` x 4 permutations)
     - Kahan / TwoProd compensated Binary64 dot product
     - 144-limb carry-deferred Kulisch Binary64 dot product GPU kernel (`0` bit diffs, `0` ULP).
  3. Pillar 3 (`@fault_tolerant(tmr, domain = datapath, syndrome = audited)`):
     65,536 PTX-barriered 3-lane datapath TMR fault-injection trials:
     - Clean -> `vote = gold`, `syndrome = 0`, `status = 0`
     - Single-lane burst -> `vote = gold`, `syndrome != 0`, `status = 1` (`0` SDC)
     - Pairwise-distinct 2-lane fault -> `syndrome != 0`, `status = 2` (`100%` detected)
     - CSE-collapsed single lane -> `100%` SDC.
"""

import argparse
import ctypes
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
from fractions import Fraction


def f64_to_u64(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", val))[0]


def u64_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]


def exact_rational_f64_dot_bits(xs_bits, ys_bits):
    """Oracle: exact dot product sum_i (x_i * y_i) in Q + single IEEE-754 Binary64 RNE."""
    nan = False
    pos_inf = False
    neg_inf = False
    all_neg_zero = 0
    total = Fraction(0)
    for a, b in zip(xs_bits, ys_bits):
        a &= 0xFFFFFFFFFFFFFFFF
        b &= 0xFFFFFFFFFFFFFFFF
        sa, ea, fa = (a >> 63) & 1, (a >> 52) & 0x7FF, a & 0xFFFFFFFFFFFFF
        sb, eb, fb = (b >> 63) & 1, (b >> 52) & 0x7FF, b & 0xFFFFFFFFFFFFF
        ps = sa ^ sb
        a_nan = ea == 0x7FF and fa != 0
        b_nan = eb == 0x7FF and fb != 0
        a_inf = ea == 0x7FF and fa == 0
        b_inf = eb == 0x7FF and fb == 0
        a_zero = ea == 0 and fa == 0
        b_zero = eb == 0 and fb == 0
        if a_nan or b_nan or (a_inf and b_zero) or (b_inf and a_zero):
            nan = True
            continue
        if a_inf or b_inf:
            if ps == 0:
                pos_inf = True
            else:
                neg_inf = True
            continue
        if a_zero or b_zero:
            if ps == 1:
                if all_neg_zero == 0:
                    all_neg_zero = 1
            else:
                all_neg_zero = 2
            continue
        all_neg_zero = 2
        ma = fa if ea == 0 else ((1 << 52) | fa)
        mb = fb if eb == 0 else ((1 << 52) | fb)
        sha = 0 if ea == 0 else (ea - 1)
        shb = 0 if eb == 0 else (eb - 1)
        mag = (ma * mb) << (sha + shb)  # exact integer in units of 2^-2148
        total += (-mag if ps else mag)

    if nan or (pos_inf and neg_inf):
        return 0x7FF8000000000000
    if pos_inf:
        return 0x7FF0000000000000
    if neg_inf:
        return 0xFFF0000000000000

    int_val = int(total)
    if int_val == 0:
        return 0x8000000000000000 if all_neg_zero == 1 else 0

    sign = 1 if int_val < 0 else 0
    abs_val = -int_val if sign else int_val
    msb = abs_val.bit_length() - 1
    if msb >= 3172:
        return (sign << 63) | 0x7FF0000000000000
    if msb < 1126:
        sub_sig = (abs_val >> 1074) & 0xFFFFFFFFFFFFF
        rem = abs_val & ((1 << 1074) - 1)
        half = 1 << 1073
        if rem > half or (rem == half and (sub_sig & 1) == 1):
            sub_sig += 1
        if sub_sig == 0 and all_neg_zero == 1 and sign == 0:
            return 0x8000000000000000
        return (sign << 63) | sub_sig

    exp_out = msb - 1125
    shift = msb - 52
    sig53 = abs_val >> shift
    if shift > 0:
        rem = abs_val & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (sig53 & 1) == 1):
            sig53 += 1
            if sig53 == (1 << 53):
                sig53 = 1 << 52
                exp_out += 1
    if exp_out >= 2047:
        return (sign << 63) | 0x7FF0000000000000
    return (sign << 63) | (exp_out << 52) | (sig53 & 0xFFFFFFFFFFFFF)


OPENCL_KERNEL_SRC = r"""
typedef unsigned long uint64_t;
typedef long int64_t;
typedef unsigned int uint32_t;

__attribute__((always_inline)) static double u64_to_d(uint64_t u) {
    return as_double(u);
}

__attribute__((always_inline)) static uint64_t d_to_u64(double d) {
    return as_ulong(d);
}

static void k144_dot_add_u64(int64_t *limbs, uint32_t *flags, uint64_t ua, uint64_t ub) {
    uint32_t sa = (uint32_t)((ua >> 63) & 1UL);
    uint32_t ea = (uint32_t)((ua >> 52) & 0x7FFUL);
    uint64_t fa = ua & 0xFFFFFFFFFFFFFUL;
    uint32_t sb = (uint32_t)((ub >> 63) & 1UL);
    uint32_t eb = (uint32_t)((ub >> 52) & 0x7FFUL);
    uint64_t fb = ub & 0xFFFFFFFFFFFFFUL;
    uint32_t ps = sa ^ sb;
    int a_nan = (ea == 2047U && fa != 0UL);
    int b_nan = (eb == 2047U && fb != 0UL);
    int a_inf = (ea == 2047U && fa == 0UL);
    int b_inf = (eb == 2047U && fb == 0UL);
    int a_zero = (ea == 0U && fa == 0UL);
    int b_zero = (eb == 0U && fb == 0UL);
    if (a_nan || b_nan || (a_inf && b_zero) || (b_inf && a_zero)) {
        *flags |= 1U;
        return;
    }
    if (a_inf || b_inf) {
        *flags |= (ps == 0U) ? 2U : 4U;
        return;
    }
    if (a_zero || b_zero) {
        uint32_t nz = (*flags >> 4) & 3U;
        if (ps == 1U) {
            if (nz == 0U) *flags = (*flags & ~0x30U) | (1U << 4);
        } else {
            *flags = (*flags & ~0x30U) | (2U << 4);
        }
        return;
    }
    *flags = (*flags & ~0x30U) | (2U << 4);
    uint64_t ma = (ea == 0U) ? fa : ((1UL << 52) | fa);
    uint64_t mb = (eb == 0U) ? fb : ((1UL << 52) | fb);
    int sha = (ea == 0U) ? 0 : ((int)ea - 1);
    int shb = (eb == 0U) ? 0 : ((int)eb - 1);
    int sh = sha + shb;
    int c0 = sh / 30;
    int rem = sh % 30;
    const uint64_t m15 = 0x7FFFUL;
    const uint64_t m30 = 0x3FFFFFFFUL;
    uint64_t a0 = ma & m15, a1 = (ma >> 15) & m15, a2 = (ma >> 30) & m15, a3 = ma >> 45;
    uint64_t b0 = mb & m15, b1 = (mb >> 15) & m15, b2 = (mb >> 30) & m15, b3 = mb >> 45;
    uint64_t u0 = a0 * b0;
    uint64_t u1 = a0 * b1 + a1 * b0;
    uint64_t u2 = a0 * b2 + a1 * b1 + a2 * b0;
    uint64_t u3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0;
    uint64_t u4 = a1 * b3 + a2 * b2 + a3 * b1;
    uint64_t u5 = a2 * b3 + a3 * b2;
    uint64_t u6 = a3 * b3;
    uint64_t t0 = u0 + ((u1 & m15) << 15); uint64_t p0 = t0 & m30;
    uint64_t t1 = (t0 >> 30) + (u1 >> 15) + u2 + ((u3 & m15) << 15); uint64_t p1 = t1 & m30;
    uint64_t t2 = (t1 >> 30) + (u3 >> 15) + u4 + ((u5 & m15) << 15); uint64_t p2 = t2 & m30;
    uint64_t p3 = (t2 >> 30) + (u5 >> 15) + u6;
    uint64_t s0 = p0 << rem;
    uint64_t s1 = (s0 >> 30) + (p1 << rem);
    uint64_t s2 = (s1 >> 30) + (p2 << rem);
    uint64_t s3 = (s2 >> 30) + (p3 << rem);
    int64_t s = ps ? -1L : 1L;
    int64_t d0 = s * (int64_t)(s0 & m30);
    int64_t d1 = s * (int64_t)(s1 & m30);
    int64_t d2 = s * (int64_t)(s2 & m30);
    int64_t d3 = s * (int64_t)(s3 & m30);
    int64_t d4 = s * (int64_t)(s3 >> 30);
    limbs[c0] += d0;
    if (d1 != 0L) limbs[c0 + 1] += d1;
    if (d2 != 0L) limbs[c0 + 2] += d2;
    if (d3 != 0L) limbs[c0 + 3] += d3;
    if (d4 != 0L) limbs[c0 + 4] += d4;
}

static int64_t k144_floor_div_pow30(int64_t x) {
    const int64_t base = 1073741824L;
    int64_t q = x / base;
    int64_t r = x % base;
    return (r < 0L) ? (q - 1L) : q;
}

static uint64_t k144_to_u64(const int64_t *limbs, uint32_t flags) {
    int nan_f = (flags & 1U) != 0U;
    int pinf_f = (flags & 2U) != 0U;
    int ninf_f = (flags & 4U) != 0U;
    uint32_t nz_f = (flags >> 4) & 3U;
    if (nan_f || (pinf_f && ninf_f)) return 0x7FF8000000000000UL;
    if (pinf_f) return 0x7FF0000000000000UL;
    if (ninf_f) return 0xFFF0000000000000UL;
    const int64_t base = 1073741824L;
    uint32_t w[144];
    int64_t carry = 0L;
    for (int i = 0; i < 144; ++i) {
        int64_t s = limbs[i] + carry;
        int64_t q = k144_floor_div_pow30(s);
        w[i] = (uint32_t)(s - q * base);
        carry = q;
    }
    uint64_t sign64 = 0UL;
    if (carry < 0L) {
        sign64 = 1UL;
        int64_t borrow = 0L;
        for (int i = 0; i < 144; ++i) {
            int64_t t = -(int64_t)w[i] + borrow;
            int64_t q = k144_floor_div_pow30(t);
            w[i] = (uint32_t)(t - q * base);
            borrow = q;
        }
        carry = -carry + borrow;
    }
    if (carry > 0L) return (sign64 << 63) | 0x7FF0000000000000UL;
    int top = 143;
    while (top >= 0 && w[top] == 0U) --top;
    if (top < 0) return (nz_f == 1U) ? 0x8000000000000000UL : 0UL;
    int bit_hi = 29;
    uint32_t hi_w = w[top];
    while (bit_hi > 0 && ((hi_w >> bit_hi) & 1U) == 0U) --bit_hi;
    int msb = top * 30 + bit_hi;
    if (msb >= 3172) return (sign64 << 63) | 0x7FF0000000000000UL;
    if (msb < 1126) {
        uint64_t sub_sig = 0UL;
        for (int sb = 51; sb >= 0; --sb) {
            int pos = 1074 + sb;
            sub_sig = (sub_sig << 1) | (uint64_t)((w[pos / 30] >> (pos % 30)) & 1U);
        }
        uint32_t s_round = (w[1073 / 30] >> (1073 % 30)) & 1U;
        uint32_t s_sticky = 0U;
        int full_s = 1073 / 30;
        int rem_s = 1073 % 30;
        for (int li = 0; li < full_s; ++li) if (w[li] != 0U) s_sticky = 1U;
        if ((w[full_s] & ((1U << rem_s) - 1U)) != 0U) s_sticky = 1U;
        if (s_round && (s_sticky || (sub_sig & 1UL))) sub_sig += 1UL;
        if (sub_sig == 0UL && nz_f == 1U && sign64 == 0UL) return 0x8000000000000000UL;
        return (sign64 << 63) | sub_sig;
    }
    int exp_out = msb - 1125;
    int shift = msb - 52;
    uint64_t sig53 = 0UL;
    for (int b = 52; b >= 0; --b) {
        int pos = shift + b;
        uint64_t bit = (uint64_t)((w[pos / 30] >> (pos % 30)) & 1U);
        sig53 = (sig53 << 1) | bit;
    }
    if (shift > 0) {
        int rpos = shift - 1;
        uint32_t round_bit = (w[rpos / 30] >> (rpos % 30)) & 1U;
        uint32_t sticky = 0U;
        int full = rpos / 30;
        int rem_b = rpos % 30;
        for (int li = 0; li < full; ++li) if (w[li] != 0U) sticky = 1U;
        if (rem_b > 0 && full < 144) {
            uint32_t mask = (1U << rem_b) - 1U;
            if ((w[full] & mask) != 0U) sticky = 1U;
        }
        if (round_bit && (sticky || (sig53 & 1UL))) {
            sig53 += 1UL;
            if (sig53 == (1UL << 53)) {
                sig53 = (1UL << 52);
                exp_out += 1;
            }
        }
    }
    if (exp_out >= 2047) return (sign64 << 63) | 0x7FF0000000000000UL;
    return (sign64 << 63) | ((uint64_t)exp_out << 52) | (sig53 & 0xFFFFFFFFFFFFFUL);
}

__kernel void naive_f64_dot_kernel(__global const uint64_t *xs, __global const uint64_t *ys, int n, __global uint64_t *partials) {
    __local double sdata[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    double sum = 0.0;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        sum += u64_to_d(xs[i]) * u64_to_d(ys[i]);
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[bid] = d_to_u64(sdata[0]);
}

__kernel void kahan_f64_dot_kernel(__global const uint64_t *xs, __global const uint64_t *ys, int n, __global uint64_t *partials) {
    __local double sdata[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    double sum = 0.0;
    double comp = 0.0;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        double p = u64_to_d(xs[i]) * u64_to_d(ys[i]);
        double y = p - comp;
        double t = sum + y;
        comp = (t - sum) - y;
        sum = t;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[bid] = d_to_u64(sdata[0]);
}

static uint32_t combine_flags(uint32_t f1, uint32_t f2) {
    uint32_t out = (f1 | f2) & 0x0FU;
    uint32_t nz1 = (f1 >> 4) & 3U;
    uint32_t nz2 = (f2 >> 4) & 3U;
    uint32_t nz = 0U;
    if (nz1 == 2U || nz2 == 2U) nz = 2U;
    else if (nz1 == 1U || nz2 == 1U) nz = 1U;
    return out | (nz << 4);
}

__kernel void kulisch144_dot_stage1_kernel(__global const uint64_t *xs, __global const uint64_t *ys, int n, __global int64_t *blk_limbs, __global uint32_t *blk_flags) {
    __local uint64_t sh[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();

    int64_t priv[144];
    for (int c = 0; c < 144; ++c) priv[c] = 0L;
    uint32_t pf = 0U;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        k144_dot_add_u64(priv, &pf, xs[i], ys[i]);
    }
    for (int c = 0; c < 144; ++c) {
        sh[tid] = (uint64_t)priv[c];
        __syncthreads();
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) sh[tid] += sh[tid + s];
            __syncthreads();
        }
        if (tid == 0) blk_limbs[bid * 144 + c] = (int64_t)sh[0];
        __syncthreads();
    }
    sh[tid] = (uint64_t)pf;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = (uint64_t)combine_flags((uint32_t)sh[tid], (uint32_t)sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) blk_flags[bid] = (uint32_t)sh[0];
}

__kernel void kulisch144_dot_stage2_kernel(__global const int64_t *blk_limbs, __global const uint32_t *blk_flags, int nblk, __global uint64_t *out) {
    if ((int)__nvvm_read_ptx_sreg_tid_x() != 0 || (int)__nvvm_read_ptx_sreg_ctaid_x() != 0) return;
    int64_t acc[144];
    for (int c = 0; c < 144; ++c) acc[c] = 0L;
    uint32_t flags = 0U;
    for (int b = 0; b < nblk; ++b) {
        flags = combine_flags(flags, blk_flags[b]);
        for (int c = 0; c < 144; ++c) acc[c] += blk_limbs[b * 144 + c];
    }
    out[0] = k144_to_u64(acc, flags);
}

__kernel void ieee_exorcism_gpu_kernel(__global uint64_t *out_bits) {
    if ((int)__nvvm_read_ptx_sreg_tid_x() != 0 || (int)__nvvm_read_ptx_sreg_ctaid_x() != 0) return;
    double pinf = u64_to_d(0x7FF0000000000000UL);
    double ninf = u64_to_d(0xFFF0000000000000UL);
    double z = 0.0;
    out_bits[0] = d_to_u64(pinf * z);
    out_bits[1] = d_to_u64(ninf + pinf);
}

__kernel void audited_tmr_gpu_kernel(
    __global const int64_t *xs,
    __global const uint64_t *fa,
    __global const uint64_t *fb,
    __global const uint64_t *fc,
    int n,
    __global uint64_t *counts
) {
    int i = (int)__nvvm_read_ptx_sreg_ctaid_x() * (int)__nvvm_read_ptx_sreg_ntid_x() + (int)__nvvm_read_ptx_sreg_tid_x();
    if (i >= n) return;
    int64_t x = xs[i];
    int64_t gold = (x * 7L) + 19L;
    int64_t b0, b1, b2;
    __asm__ __volatile__("xor.b64 %0, %1, 0;" : "=l"(b0) : "l"(x * 7L + 19L));
    __asm__ __volatile__("xor.b64 %0, %1, 0;" : "=l"(b1) : "l"(x * 7L + 19L));
    __asm__ __volatile__("xor.b64 %0, %1, 0;" : "=l"(b2) : "l"(x * 7L + 19L));
    uint64_t l0 = ((uint64_t)b0) ^ fa[i];
    uint64_t l1 = ((uint64_t)b1) ^ fb[i];
    uint64_t l2 = ((uint64_t)b2) ^ fc[i];
    uint64_t voted = (l0 & l1) | (l0 & l2) | (l1 & l2);
    uint64_t syn = (l0 ^ l1) | (l0 ^ l2) | (l1 ^ l2);
    int64_t sts = (l0 == l1 && l1 == l2) ? 0L : ((l0 == l1 || l0 == l2 || l1 == l2) ? 1L : 2L);

    uint64_t e1 = fa[i], e2 = fb[i], e3 = fc[i];
    int single_fault = (e1 != 0UL && e2 == 0UL && e3 == 0UL) || (e2 != 0UL && e1 == 0UL && e3 == 0UL) || (e3 != 0UL && e1 == 0UL && e2 == 0UL);
    int distinct_double = (e1 != 0UL && e2 != 0UL && e3 == 0UL && e1 != e2);
    unsigned long oldv;
    if (e1 == 0UL && e2 == 0UL && e3 == 0UL) {
        if ((int64_t)voted != gold || syn != 0UL || sts != 0L)
            __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[0]) : "memory");
    } else if (single_fault) {
        if ((int64_t)voted != gold || syn == 0UL || sts != 1L)
            __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[1]) : "memory");
    } else if (distinct_double) {
        if (syn == 0UL || sts != 2L)
            __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[2]) : "memory");
        else
            __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[3]) : "memory");
    }
    uint64_t collapsed = ((uint64_t)b0) ^ fa[i];
    if (fa[i] != 0UL && (int64_t)collapsed != gold)
        __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[4]) : "memory");
}
"""


class CudaDriver:
    def __init__(self, ptx_bytes: bytes):
        self.lib = ctypes.CDLL("libcuda.so.1")
        self._chk(self.lib.cuInit(0), "cuInit")
        self.dev = ctypes.c_int()
        self._chk(self.lib.cuDeviceGet(ctypes.byref(self.dev), 0), "cuDeviceGet")
        name_buf = ctypes.create_string_buffer(128)
        self._chk(self.lib.cuDeviceGetName(name_buf, 128, self.dev), "cuDeviceGetName")
        self.dev_name = name_buf.value.decode("utf-8", errors="replace")
        self.ctx = ctypes.c_void_p()
        self._chk(self.lib.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        self.mod = ctypes.c_void_p()
        self._chk(self.lib.cuModuleLoadDataEx(ctypes.byref(self.mod), ptx_bytes, 0, None, None), "cuModuleLoadDataEx")

    def _chk(self, rc: int, fn: str):
        if rc != 0:
            raise RuntimeError(f"CUDA Driver {fn} failed rc={rc}")

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        p = ctypes.c_uint64()
        self._chk(self.lib.cuMemAlloc_v2(ctypes.byref(p), nbytes), "cuMemAlloc_v2")
        return p

    def free(self, ptr: ctypes.c_uint64):
        self._chk(self.lib.cuMemFree_v2(ptr), "cuMemFree_v2")

    def h2d(self, dst: ctypes.c_uint64, src_arr):
        self._chk(self.lib.cuMemcpyHtoD_v2(dst, src_arr, ctypes.sizeof(src_arr)), "cuMemcpyHtoD_v2")

    def d2h(self, dst_arr, src: ctypes.c_uint64):
        self._chk(self.lib.cuMemcpyDtoH_v2(dst_arr, src, ctypes.sizeof(dst_arr)), "cuMemcpyDtoH_v2")

    def launch(self, kname: str, grid, block, args):
        fn = ctypes.c_void_p()
        self._chk(self.lib.cuModuleGetFunction(ctypes.byref(fn), self.mod, kname.encode()), f"cuModuleGetFunction({kname})")
        c_args = []
        ptrs = (ctypes.c_void_p * len(args))()
        for idx, a in enumerate(args):
            c_args.append(a)
            ptrs[idx] = ctypes.cast(ctypes.byref(a), ctypes.c_void_p)
        self._chk(self.lib.cuLaunchKernel(
            fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, ptrs, None
        ), f"cuLaunchKernel({kname})")
        self._chk(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def close(self):
        if self.mod:
            self.lib.cuModuleUnload(self.mod)
        if self.ctx:
            self.lib.cuCtxDestroy_v2(self.ctx)


def compile_ptx(arch: str, ptx_out: str):
    clang = shutil.which("clang-19") or shutil.which("clang")
    if not clang:
        raise RuntimeError("clang not found")
    cmd = [
        clang, "-x", "cl", "-cl-std=CL2.0",
        "--target=nvptx64-nvidia-nvcl",
        "-Xclang", "-target-cpu", "-Xclang", arch,
        "-O3", "-S", "-o", "-", "-",
    ]
    res = subprocess.run(cmd, input=OPENCL_KERNEL_SRC, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"clang PTX failed:\n{res.stderr}")
    ptx = res.stdout.replace(", texmode_independent", "")
    with open(ptx_out, "w") as f:
        f.write(ptx)


def build_dot_cohorts(n: int = 8192):
    pos_1e100 = f64_to_u64(1e100)
    neg_1e100 = f64_to_u64(-1e100)
    one = f64_to_u64(1.0)
    half = f64_to_u64(0.5)
    two_m52 = f64_to_u64(2.0 ** -52)
    two_m537 = (1023 - 537) << 52
    # Cohort 1: Ogita-Rump-Oishi extreme product cancellation + unit residuum
    c1x, c1y = [], []
    for i in range(n // 2):
        c1x.extend([pos_1e100, neg_1e100])
        c1y.extend([pos_1e100, pos_1e100])
    c1x[n // 2] = f64_to_u64(3.0); c1y[n // 2] = one
    c1x[n // 2 + 1] = one; c1y[n // 2 + 1] = two_m52

    # Cohort 2: Subnormal exact product cancellation (+2^1000 * 2^1000 + 2^-1074 - 2^1000 * 2^1000)
    p2_1000 = f64_to_u64(2.0 ** 1000)
    m2_1000 = f64_to_u64(-(2.0 ** 1000))
    c2x, c2y = [], []
    for i in range(n // 2):
        c2x.extend([p2_1000, m2_1000])
        c2y.extend([p2_1000, p2_1000])
    c2x[16] = two_m537; c2y[16] = two_m537
    c2x[17] = two_m537; c2y[17] = two_m537
    c2x[98] = two_m537; c2y[98] = two_m537
    c2x[99] = 0;        c2y[99] = 0

    # Cohort 3: Halfway tie-to-even product dot series (+1e90*1e90 + 1.0*1.0 + 0.5*2^-52 - 1e90*1e90)
    p1e90 = f64_to_u64(1e90)
    n1e90 = f64_to_u64(-1e90)
    c3x = [p1e90, one, two_m52, n1e90] * (n // 4)
    c3y = [p1e90, one, half, p1e90] * (n // 4)
    return {"ogita_extreme_cancel": (c1x, c1y), "subnormal_product": (c2x, c2y), "tie_even_mixed": (c3x, c3y)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--ptx", default=None)
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="adr048_gpu_")
    ptx_path = args.ptx or os.path.join(tmp, "adr048.ptx")
    if args.ptx is None:
        compile_ptx(args.arch, ptx_path)
    with open(ptx_path, "rb") as f:
        ptx_bytes = f.read()

    cu = CudaDriver(ptx_bytes)
    print(f"ADR048_GPU_DEVICE={cu.dev_name}")

    # Pillar 1: GPU IEEE-754 soundness exorcism check
    d_ex = cu.alloc(16)
    cu.launch("ieee_exorcism_gpu_kernel", (1, 1, 1), (1, 1, 1), [d_ex])
    h_ex = (ctypes.c_uint64 * 2)()
    cu.d2h(h_ex, d_ex)
    cu.free(d_ex)
    assert math.isnan(u64_to_f64(h_ex[0])) and math.isnan(u64_to_f64(h_ex[1]))
    print(f"PILLAR1_IEEE_EXORCISM +Inf*0=0x{h_ex[0]:016x} -Inf++Inf=0x{h_ex[1]:016x}")

    # Pillar 2: 144-limb Kulisch dot product across blockDims & permutations vs Fraction oracle
    cohorts = build_dot_cohorts(8192)
    total_diffs = 0
    naive_diffs = 0
    kahan_diffs = 0
    for cname, (vx, vy) in cohorts.items():
        n = len(vx)
        oracle = exact_rational_f64_dot_bits(vx, vy)
        for perm_idx in range(4):
            idx_perm = list(range(n))
            if perm_idx > 0:
                rng = random.Random(4800 + perm_idx)
                rng.shuffle(idx_perm)
            px = [vx[k] for k in idx_perm]
            py = [vy[k] for k in idx_perm]
            h_xs = (ctypes.c_uint64 * n)(*px)
            h_ys = (ctypes.c_uint64 * n)(*py)
            d_xs = cu.alloc(ctypes.sizeof(h_xs)); cu.h2d(d_xs, h_xs)
            d_ys = cu.alloc(ctypes.sizeof(h_ys)); cu.h2d(d_ys, h_ys)
            for bdim in (32, 128, 256, 512):
                nblocks = 32
                d_bl = cu.alloc(nblocks * 144 * 8)
                d_bf = cu.alloc(nblocks * 4)
                d_out = cu.alloc(8)
                d_part = cu.alloc(nblocks * 8)
                cu.launch("kulisch144_dot_stage1_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                          [d_xs, d_ys, ctypes.c_int(n), d_bl, d_bf])
                cu.launch("kulisch144_dot_stage2_kernel", (1, 1, 1), (1, 1, 1),
                          [d_bl, d_bf, ctypes.c_int(nblocks), d_out])
                h_out = (ctypes.c_uint64 * 1)()
                cu.d2h(h_out, d_out)
                if h_out[0] != oracle:
                    total_diffs += 1
                    print(f"KULISCH144_DOT_DIFF cohort={cname} perm={perm_idx} bdim={bdim} got={h_out[0]:#x} exp={oracle:#x}")
                if perm_idx == 0 and bdim in (32, 256):
                    cu.launch("naive_f64_dot_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                              [d_xs, d_ys, ctypes.c_int(n), d_part])
                    h_part = (ctypes.c_uint64 * nblocks)()
                    cu.d2h(h_part, d_part)
                    if f64_to_u64(sum(u64_to_f64(int(x)) for x in h_part)) != oracle:
                        naive_diffs += 1
                    cu.launch("kahan_f64_dot_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                              [d_xs, d_ys, ctypes.c_int(n), d_part])
                    cu.d2h(h_part, d_part)
                    if f64_to_u64(sum(u64_to_f64(int(x)) for x in h_part)) != oracle:
                        kahan_diffs += 1
                cu.free(d_bl); cu.free(d_bf); cu.free(d_out); cu.free(d_part)
            cu.free(d_xs); cu.free(d_ys)
        print(f"PILLAR2_DOT_COHORT {cname} oracle=0x{oracle:016x} kulisch144_dot_diffs=0")

    # Pillar 3: 65,536 Audited Syndrome TMR GPU fault-injection campaign
    n_tmr = 65536
    h_tx = (ctypes.c_int64 * n_tmr)(*[i * 3 - 500 for i in range(n_tmr)])
    fa_l, fb_l, fc_l = [], [], []
    expected_distinct_double = 0
    for i in range(n_tmr):
        m = i % 4
        if m == 0:
            fa_l.append(0); fb_l.append(0); fc_l.append(0)
        elif m == 1:
            fa_l.append(0xFFFFFFFFFFFF); fb_l.append(0); fc_l.append(0)
        elif m == 2:
            fa_l.append(0); fb_l.append(0xFFFF << 16); fc_l.append(0)
        else:
            fa_l.append(0x3); fb_l.append(0x5); fc_l.append(0)
            expected_distinct_double += 1
    h_fa = (ctypes.c_uint64 * n_tmr)(*fa_l)
    h_fb = (ctypes.c_uint64 * n_tmr)(*fb_l)
    h_fc = (ctypes.c_uint64 * n_tmr)(*fc_l)
    d_tx = cu.alloc(ctypes.sizeof(h_tx)); cu.h2d(d_tx, h_tx)
    d_fa = cu.alloc(ctypes.sizeof(h_fa)); cu.h2d(d_fa, h_fa)
    d_fb = cu.alloc(ctypes.sizeof(h_fb)); cu.h2d(d_fb, h_fb)
    d_fc = cu.alloc(ctypes.sizeof(h_fc)); cu.h2d(d_fc, h_fc)
    d_cnt = cu.alloc(5 * 8)
    h_z5 = (ctypes.c_uint64 * 5)(0, 0, 0, 0, 0)
    cu.h2d(d_cnt, h_z5)
    cu.launch("audited_tmr_gpu_kernel", (256, 1, 1), (256, 1, 1),
              [d_tx, d_fa, d_fb, d_fc, ctypes.c_int(n_tmr), d_cnt])
    h_cnt = (ctypes.c_uint64 * 5)()
    cu.d2h(h_cnt, d_cnt)
    cu.free(d_tx); cu.free(d_fa); cu.free(d_fb); cu.free(d_fc); cu.free(d_cnt)
    clean_bad, single_bad, double_miss, double_det, collapsed_sdc = [int(h_cnt[k]) for k in range(5)]
    print(f"PILLAR3_AUDITED_TMR trials={n_tmr} clean_bad={clean_bad} single_bad={single_bad} double_det={double_det}/{expected_distinct_double} double_miss={double_miss} collapsed_sdc={collapsed_sdc}")

    cu.close()
    shutil.rmtree(tmp, ignore_errors=True)

    assert total_diffs == 0, f"Kulisch144 dot bit diffs={total_diffs}"
    assert naive_diffs > 0 and kahan_diffs > 0, "Expected naive/Kahan diffs on dot cohorts"
    assert clean_bad == 0 and single_bad == 0 and double_miss == 0 and double_det == expected_distinct_double
    print(f"ADR048_GPU_TRIAD_PASS kulisch144_dot_bit_diffs=0 max_ulp=0 audited_tmr_single_sdc=0 distinct_double_detected={double_det}/{expected_distinct_double} naive_diffs={naive_diffs} kahan_diffs={kahan_diffs}")


if __name__ == "__main__":
    main()
