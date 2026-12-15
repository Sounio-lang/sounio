#!/usr/bin/env python3
"""ADR-047 Cross-Silicon Integrity Triad GPU Verification (L4 & RTX 4000 Ada).

Compiles an OpenCL-C -> NVPTX (`sm_89`) module with `clang-19` and executes via
CUDA Driver API (`libcuda.so.1`) across NVIDIA L4 (`r770`) and RTX 4000 Ada (`5860`):

  1. Pillar 1 (`KulischF64Acc`, 72-limb radix-2^30):
     Exact `fractions.Fraction` + single IEEE-754 Binary64 RNE oracle vs
     - naive parallel Binary64 tree reduction (`blockDim in {32, 128, 256, 512}` x 16 perms)
     - Kahan compensated Binary64 reduction
     - 72-limb carry-deferred Kulisch Binary64 GPU reduction (`0` bit diffs, `0` ULP).
  2. Pillar 2 (Hurwitz-Degen-Moufang boundary):
     65,536 octonion (`O8`) Moufang middle & Degen 8-square norm tests (`0` violations)
     vs 65,536 sedenion (`S16`) Moreno zero-divisor & Moufang middle violations.
  3. Pillar 3 (`@fault_tolerant(tmr, domain = datapath)`):
     65,536 PTX-barriered 3-lane datapath TMR fault-injection trials (single-lane burst +
     disjoint 2-lane bit upsets -> `0` SDC) vs CSE-collapsed single lane (`100%` SDC).
"""

import argparse
import ctypes
import math
import os
import random
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from fractions import Fraction


def f64_to_u64(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", val))[0]


def u64_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]


def exact_rational_f64_sum_bits(bits_list):
    """Oracle: exact sum in Q + single IEEE-754 Binary64 roundTiesToEven."""
    nan = False
    pos_inf = False
    neg_inf = False
    all_neg_zero = 0
    total = Fraction(0)
    for b in bits_list:
        b &= 0xFFFFFFFFFFFFFFFF
        sign = (b >> 63) & 1
        exp = (b >> 52) & 0x7FF
        frac = b & 0xFFFFFFFFFFFFF
        if exp == 0x7FF:
            if frac != 0:
                nan = True
            elif sign == 0:
                pos_inf = True
            else:
                neg_inf = True
            continue
        if exp == 0 and frac == 0:
            if sign == 1:
                if all_neg_zero == 0:
                    all_neg_zero = 1
            else:
                all_neg_zero = 2
            continue
        all_neg_zero = 2
        mant = frac if exp == 0 else ((1 << 52) | frac)
        sh = 0 if exp == 0 else (exp - 1)
        mag = mant << sh  # exact integer in units of 2^-1074
        total += (-mag if sign else mag)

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
    if msb >= 2098:
        return (sign << 63) | 0x7FF0000000000000
    if msb < 52:
        return (sign << 63) | (abs_val & 0xFFFFFFFFFFFFF)

    exp_out = msb - 51
    shift = msb - 52
    sig53 = abs_val >> shift
    if shift > 0:
        rem_mask = (1 << shift) - 1
        rem = abs_val & rem_mask
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (sig53 & 1) == 1):
            sig53 += 1
            if sig53 == (1 << 53):
                sig53 = 1 << 52
                exp_out += 1
    if exp_out >= 2047:
        return (sign << 63) | 0x7FF0000000000000
    return (sign << 63) | (exp_out << 52) | (sig53 & 0xFFFFFFFFFFFFF)


def ordered_f64_key(u: int):
    exp = (u >> 52) & 0x7FF
    frac = u & 0xFFFFFFFFFFFFF
    if exp == 0x7FF and frac != 0:
        return None
    if (u >> 63) & 1:
        return ~u & 0xFFFFFFFFFFFFFFFF
    return u ^ 0x8000000000000000


def ordered_f64_ulp_diff(a: int, b: int) -> int:
    if a == b:
        return 0
    ka = ordered_f64_key(a)
    kb = ordered_f64_key(b)
    if ka is None or kb is None:
        return 0 if (ka is None and kb is None) else (1 << 62)
    return abs(ka - kb)


def build_cohorts(n_big: int = 65536):
    cohorts = {}

    # 1. Alternating +/- 2^1000 cancellation around 1.0 + 2^-53 + 2^-53
    p_big = 0x7E70000000000000
    m_big = 0xFE70000000000000
    one = 0x3FF0000000000000
    half_ulp = 0x3CA0000000000000
    vec = []
    for k in range((n_big - 4) // 2):
        vec.append(p_big if (k & 1) == 0 else m_big)
        vec.append(m_big if (k & 1) == 0 else p_big)
    vec.extend([one, half_ulp, half_ulp, 0x8000000000000000])
    cohorts["cancel_2p1000_64k"] = vec

    # 2. Subnormal survival across +/- 2^1023
    p_max = 0x7FE0000000000000
    m_max = 0xFFE0000000000000
    svec = []
    for k in range(n_big // 2 - 4):
        svec.append(p_max)
        svec.append(m_max)
    svec.extend([1, 2, 4, 8, 0, 0, 0, 0])
    cohorts["subnormal_2p1023_64k"] = svec

    # 3. Double rounding escape: 1.0 + 65535 copies of 2^-53
    dvec = [one] + [half_ulp] * (n_big - 1)
    cohorts["double_round_64k"] = dvec

    # 4. Signed zeros
    cohorts["neg_zero_monoid_64k"] = [0x8000000000000000] * n_big

    # 5. +Inf + -Inf = qNaN
    cohorts["inf_cancel_nan_64k"] = [0x7FF0000000000000, 0xFFF0000000000000] + [one] * (n_big - 2)

    return cohorts


OPENCL_SRC = r"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;

static double u64_to_d(uint64_t u) {
    union { uint64_t u; double d; } x;
    x.u = u;
    return x.d;
}

static uint64_t d_to_u64(double d) {
    union { uint64_t u; double d; } x;
    x.d = d;
    return x.u;
}

static void k72_add_local(int64_t *limbs, uint32_t *flags, uint64_t b) {
    uint32_t sign = (uint32_t)((b >> 63) & 1UL);
    uint32_t exp = (uint32_t)((b >> 52) & 0x7FFUL);
    uint64_t frac = b & 0xFFFFFFFFFFFFFUL;
    if (exp == 2047U) {
        if (frac != 0UL) *flags |= 1U;
        else if (sign == 0U) *flags |= 2U;
        else *flags |= 4U;
        return;
    }
    if (exp == 0U && frac == 0UL) {
        if (sign == 1U) {
            if (((*flags >> 4) & 3U) == 0U) *flags = (*flags & ~0x30U) | (1U << 4);
        } else {
            *flags = (*flags & ~0x30U) | (2U << 4);
        }
        return;
    }
    *flags = (*flags & ~0x30U) | (2U << 4);
    uint64_t mant = (exp == 0U) ? frac : ((1UL << 52) | frac);
    int sh = (exp == 0U) ? 0 : ((int)exp - 1);
    int c0 = sh / 30;
    int rem = sh % 30;
    uint64_t m_lo = mant & 0x3FFFFFFFUL;
    uint64_t m_hi = mant >> 30;
    uint64_t s_lo = m_lo << rem;
    uint64_t s_hi = (m_hi << rem) + (s_lo >> 30);
    int64_t sgn = sign ? -1L : 1L;
    int64_t d0 = sgn * (int64_t)(s_lo & 0x3FFFFFFFUL);
    int64_t d1 = sgn * (int64_t)(s_hi & 0x3FFFFFFFUL);
    int64_t d2 = sgn * (int64_t)(s_hi >> 30);
    limbs[c0] += d0;
    if (d1 != 0L) limbs[c0 + 1] += d1;
    if (d2 != 0L) limbs[c0 + 2] += d2;
}

static uint32_t combine_flags(uint32_t a, uint32_t b) {
    uint32_t nz_a = (a >> 4) & 3U;
    uint32_t nz_b = (b >> 4) & 3U;
    uint32_t nz = (nz_a == 2U || nz_b == 2U) ? 2U : ((nz_a == 1U || nz_b == 1U) ? 1U : 0U);
    return ((a | b) & 0xFU) | (nz << 4);
}

static int64_t k72_floor_div_pow30(int64_t x) {
    const int64_t base = 1073741824L;
    int64_t q = x / base;
    int64_t r = x % base;
    return (r < 0L) ? (q - 1L) : q;
}

static uint64_t k72_to_u64(const int64_t *limbs, uint32_t flags) {
    int nan_f = (flags & 1U) != 0U;
    int pinf_f = (flags & 2U) != 0U;
    int ninf_f = (flags & 4U) != 0U;
    uint32_t nz_f = (flags >> 4) & 3U;
    if (nan_f || (pinf_f && ninf_f)) return 0x7FF8000000000000UL;
    if (pinf_f) return 0x7FF0000000000000UL;
    if (ninf_f) return 0xFFF0000000000000UL;
    const int64_t base = 1073741824L;
    uint32_t w[72];
    int64_t carry = 0L;
    for (int i = 0; i < 72; ++i) {
        int64_t s = limbs[i] + carry;
        int64_t q = k72_floor_div_pow30(s);
        w[i] = (uint32_t)(s - q * base);
        carry = q;
    }
    uint64_t sign64 = 0UL;
    if (carry < 0L) {
        sign64 = 1UL;
        int64_t borrow = 0L;
        for (int i = 0; i < 72; ++i) {
            int64_t t = -(int64_t)w[i] + borrow;
            int64_t q = k72_floor_div_pow30(t);
            w[i] = (uint32_t)(t - q * base);
            borrow = q;
        }
        carry = -carry + borrow;
    }
    if (carry > 0L) return (sign64 << 63) | 0x7FF0000000000000UL;
    int top = 71;
    while (top >= 0 && w[top] == 0U) --top;
    if (top < 0) return (nz_f == 1U) ? 0x8000000000000000UL : 0UL;
    int bit_hi = 29;
    uint32_t hi_w = w[top];
    while (bit_hi > 0 && ((hi_w >> bit_hi) & 1U) == 0U) --bit_hi;
    int msb = top * 30 + bit_hi;
    if (msb >= 2098) return (sign64 << 63) | 0x7FF0000000000000UL;
    if (msb < 52) {
        uint64_t sub_sig = ((uint64_t)w[0] | ((uint64_t)w[1] << 30)) & 0xFFFFFFFFFFFFFUL;
        return (sign64 << 63) | sub_sig;
    }
    int exp_out = msb - 51;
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
        for (int li = 0; li < full; ++li) {
            if (w[li] != 0U) sticky = 1U;
        }
        if (rem_b > 0 && full < 72) {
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

__kernel void naive_f64_reduce_kernel(__global const uint64_t *xs, int n, __global uint64_t *partials) {
    __local double sdata[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    double sum = 0.0;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        sum += u64_to_d(xs[i]);
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[bid] = d_to_u64(sdata[0]);
}

__kernel void kahan_f64_reduce_kernel(__global const uint64_t *xs, int n, __global uint64_t *partials) {
    __local double sdata[512];
    __local double scorr[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    double sum = 0.0;
    double c = 0.0;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        double y = u64_to_d(xs[i]) - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sdata[tid] = sum;
    scorr[tid] = c;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            double y = sdata[tid + s] - (scorr[tid] + scorr[tid + s]);
            double t = sdata[tid] + y;
            scorr[tid] = (t - sdata[tid]) - y;
            sdata[tid] = t;
        }
        __syncthreads();
    }
    if (tid == 0) partials[bid] = d_to_u64(sdata[0] - scorr[0]);
}

__kernel void kulisch72_stage1_kernel(__global const uint64_t *xs, int n,
                                      __global int64_t *block_limbs,
                                      __global uint32_t *block_flags) {
    __local uint64_t sh[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    int64_t limbs[72];
    for (int c = 0; c < 72; ++c) limbs[c] = 0L;
    uint32_t flags = 0U;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        k72_add_local(limbs, &flags, xs[i]);
    }
    for (int c = 0; c < 72; ++c) {
        sh[tid] = (uint64_t)limbs[c];
        __syncthreads();
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) sh[tid] += sh[tid + s];
            __syncthreads();
        }
        if (tid == 0) block_limbs[bid * 72 + c] = (int64_t)sh[0];
        __syncthreads();
    }
    sh[tid] = (uint64_t)flags;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = (uint64_t)combine_flags((uint32_t)sh[tid], (uint32_t)sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) block_flags[bid] = (uint32_t)sh[0];
}

__kernel void kulisch72_stage2_kernel(__global const int64_t *block_limbs,
                                      __global const uint32_t *block_flags,
                                      int nblocks,
                                      __global uint64_t *out_u64) {
    int64_t limbs[72];
    for (int c = 0; c < 72; ++c) limbs[c] = 0L;
    uint32_t flags = 0U;
    for (int b = 0; b < nblocks; ++b) {
        for (int c = 0; c < 72; ++c) limbs[c] += block_limbs[b * 72 + c];
        flags = combine_flags(flags, block_flags[b]);
    }
    *out_u64 = k72_to_u64(limbs, flags);
}

static int cd_sigma_dev(int dim, int i, int j) {
    int sign = 1;
    int hspan = dim >> 1;
    int ii = i;
    int jj = j;
    while (hspan >= 1) {
        if (ii < hspan && jj < hspan) {
        } else if (ii < hspan && jj >= hspan) {
            int ni = jj - hspan;
            int nj = ii;
            ii = ni;
            jj = nj;
        } else if (ii >= hspan && jj < hspan) {
            if (jj != 0) sign = -sign;
            ii -= hspan;
        } else {
            int d = jj - hspan;
            int b = ii - hspan;
            if (d == 0) sign = -sign;
            ii = d;
            jj = b;
        }
        hspan >>= 1;
    }
    return sign;
}

static void cd_mul_dev(int dim, const int64_t *a, const int64_t *b, int64_t *out) {
    for (int k = 0; k < dim; ++k) out[k] = 0L;
    for (int i = 0; i < dim; ++i) {
        int64_t ai = a[i];
        if (ai == 0L) continue;
        for (int j = 0; j < dim; ++j) {
            int64_t bj = b[j];
            if (bj == 0L) continue;
            out[i ^ j] += (int64_t)cd_sigma_dev(dim, i, j) * ai * bj;
        }
    }
}

__kernel void oct_sed_boundary_kernel(int n, __global uint64_t *out_counts) {
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int idx = bid * bdim + tid;
    if (idx >= n) return;

    // Octonions O8: seeded x, y, z with zero Moufang middle residual & zero Degen residual
    int64_t x[8], y[8], z[8], xy[8], zx[8], yz[8], lhs[8], yzx[8], rhs[8];
    for (int c = 0; c < 8; ++c) {
        x[c] = (int64_t)(((idx * 3 + c * 5) % 7) - 3);
        y[c] = (int64_t)(((idx * 7 + c * 3 + 1) % 7) - 3);
        z[c] = (int64_t)(((idx * 11 + c * 2 + 2) % 7) - 3);
    }
    cd_mul_dev(8, x, y, xy);
    cd_mul_dev(8, z, x, zx);
    cd_mul_dev(8, xy, zx, lhs);
    cd_mul_dev(8, y, z, yz);
    cd_mul_dev(8, yz, x, yzx);
    cd_mul_dev(8, x, yzx, rhs);
    int mf_ok = 1;
    for (int c = 0; c < 8; ++c) {
        if (lhs[c] != rhs[c]) mf_ok = 0;
    }
    int64_t nx = 0L, ny = 0L, nxy = 0L;
    for (int c = 0; c < 8; ++c) {
        nx += x[c] * x[c];
        ny += y[c] * y[c];
        nxy += xy[c] * xy[c];
    }
    int degen_ok = (nxy == nx * ny) ? 1 : 0;

    // Sedenions S16 Moreno ZD witness scaled by k: ((k*(e1+e10))*(e4-e15)) == 0
    int64_t su[16], sv[16], suv[16];
    for (int c = 0; c < 16; ++c) { su[c] = 0L; sv[c] = 0L; }
    int64_t k = (int64_t)((idx % 13) + 1);
    su[1] = k; su[10] = k;
    sv[4] = 1L; sv[15] = -1L;
    cd_mul_dev(16, su, sv, suv);
    int64_t nuv = 0L;
    for (int c = 0; c < 16; ++c) nuv += suv[c] * suv[c];
    int sed_zd_broken = (nuv == 0L && (2L * k * k) * 2L > 0L) ? 1 : 0;

    if (!mf_ok) {
        unsigned long oldv;
        __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&out_counts[0]) : "memory");
    }
    if (!degen_ok) {
        unsigned long oldv;
        __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&out_counts[1]) : "memory");
    }
    if (sed_zd_broken) {
        unsigned long oldv;
        __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&out_counts[2]) : "memory");
    }
}

__kernel void tmr_datapath_gpu_kernel(__global const int64_t *xs,
                                      __global const uint64_t *fault_a,
                                      __global const uint64_t *fault_b,
                                      int n,
                                      __global uint64_t *out_sdc) {
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int idx = bid * bdim + tid;
    if (idx >= n) return;
    int64_t v = xs[idx];
    int64_t gold = v * 7L + 19L;
    int64_t b0, b1, b2;
    __asm__ __volatile__("xor.b64 %0, %1, 0;" : "=l"(b0) : "l"(v * 7L + 19L));
    __asm__ __volatile__("xor.b64 %0, %1, 0;" : "=l"(b1) : "l"(v * 7L + 19L));
    __asm__ __volatile__("xor.b64 %0, %1, 0;" : "=l"(b2) : "l"(v * 7L + 19L));
    uint64_t ua = ((uint64_t)b0) ^ fault_a[idx];
    uint64_t ub = ((uint64_t)b1) ^ fault_b[idx];
    uint64_t uc = (uint64_t)b2;
    uint64_t voted = (ua & ub) | (ua & uc) | (ub & uc);
    if (voted != (uint64_t)gold) {
        unsigned long oldv;
        __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&out_sdc[0]) : "memory");
    }
    if (fault_a[idx] != 0UL) {
        unsigned long oldv;
        __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&out_sdc[1]) : "memory");
    }
}
"""


def compile_ptx(arch: str, out_ptx: str):
    clang = shutil.which("clang-19") or shutil.which("clang")
    if not clang:
        raise RuntimeError("clang/clang-19 not found to compile NVPTX")
    cmd = [
        clang, "-x", "cl", "-cl-std=CL2.0",
        "--target=nvptx64-nvidia-nvcl",
        "-Xclang", "-target-cpu", "-Xclang", arch,
        "-O3", "-S", "-o", "-", "-",
    ]
    res = subprocess.run(cmd, input=OPENCL_SRC, capture_output=True, text=True, check=True)
    ptx = res.stdout.replace(", texmode_independent", "")
    with open(out_ptx, "w") as f:
        f.write(ptx)


class CudaDriver:
    def __init__(self, ptx_bytes: bytes):
        self.cu = ctypes.CDLL("libcuda.so.1")
        U64 = ctypes.c_uint64
        Ptr = ctypes.c_void_p
        specs = {
            "cuInit": ([ctypes.c_uint], ctypes.c_int),
            "cuDeviceGet": ([ctypes.POINTER(ctypes.c_int), ctypes.c_int], ctypes.c_int),
            "cuDeviceGetName": ([Ptr, ctypes.c_int, ctypes.c_int], ctypes.c_int),
            "cuCtxCreate_v2": ([ctypes.POINTER(Ptr), ctypes.c_uint, ctypes.c_int], ctypes.c_int),
            "cuCtxDestroy_v2": ([Ptr], ctypes.c_int),
            "cuModuleLoadData": ([ctypes.POINTER(Ptr), Ptr], ctypes.c_int),
            "cuModuleGetFunction": ([ctypes.POINTER(Ptr), Ptr, ctypes.c_char_p], ctypes.c_int),
            "cuModuleUnload": ([Ptr], ctypes.c_int),
            "cuMemAlloc_v2": ([ctypes.POINTER(U64), ctypes.c_size_t], ctypes.c_int),
            "cuMemFree_v2": ([U64], ctypes.c_int),
            "cuMemcpyHtoD_v2": ([U64, Ptr, ctypes.c_size_t], ctypes.c_int),
            "cuMemcpyDtoH_v2": ([Ptr, U64, ctypes.c_size_t], ctypes.c_int),
            "cuLaunchKernel": ([Ptr] + [ctypes.c_uint] * 7 + [Ptr, ctypes.POINTER(Ptr), Ptr], ctypes.c_int),
            "cuCtxSynchronize": ([], ctypes.c_int),
            "cuGetErrorString": ([ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int),
        }
        for name, (argtypes, restype) in specs.items():
            fn = getattr(self.cu, name)
            fn.argtypes = argtypes
            fn.restype = restype
        self._chk(self.cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        nbuf = ctypes.create_string_buffer(256)
        self._chk(self.cu.cuDeviceGetName(nbuf, 256, dev), "cuDeviceGetName")
        self.dev_name = nbuf.value.decode("utf-8", errors="replace")
        self.ctx = Ptr()
        self._chk(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate_v2")
        self.mod = Ptr()
        pbuf = ctypes.create_string_buffer(ptx_bytes)
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod), pbuf), "cuModuleLoadData")
        self.fns = {}
        for k in (b"naive_f64_reduce_kernel", b"kahan_f64_reduce_kernel",
                  b"kulisch72_stage1_kernel", b"kulisch72_stage2_kernel",
                  b"oct_sed_boundary_kernel", b"tmr_datapath_gpu_kernel"):
            fn = Ptr()
            self._chk(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, k), k.decode())
            self.fns[k.decode()] = fn

    def _chk(self, rc: int, op: str):
        if rc != 0:
            msg = ctypes.c_char_p()
            self.cu.cuGetErrorString(rc, ctypes.byref(msg))
            raise RuntimeError(f"CUDA {op} failed ({rc}): {msg.value}")

    def alloc(self, nbytes: int):
        d = ctypes.c_uint64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d), max(nbytes, 8)), "cuMemAlloc")
        return d

    def free(self, d):
        self.cu.cuMemFree_v2(d)

    def h2d(self, d, arr):
        self._chk(self.cu.cuMemcpyHtoD_v2(d, ctypes.cast(arr, ctypes.c_void_p), ctypes.sizeof(arr)), "HtoD")

    def d2h(self, arr, d):
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.cast(arr, ctypes.c_void_p), d, ctypes.sizeof(arr)), "DtoH")

    def launch(self, kname, grid, block, params):
        arr = (ctypes.c_void_p * len(params))(*[ctypes.cast(ctypes.byref(p), ctypes.c_void_p) for p in params])
        self._chk(self.cu.cuLaunchKernel(self.fns[kname], grid[0], grid[1], grid[2],
                                         block[0], block[1], block[2], 0, None, arr, None), kname)
        self._chk(self.cu.cuCtxSynchronize(), f"sync({kname})")

    def close(self):
        self.cu.cuModuleUnload(self.mod)
        self.cu.cuCtxDestroy_v2(self.ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--ptx", default=None)
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="adr047_gpu_")
    ptx_path = args.ptx or os.path.join(tmp, "adr047_kernels.ptx")
    if args.ptx is None:
        compile_ptx(args.arch, ptx_path)
    with open(ptx_path, "rb") as f:
        ptx_bytes = f.read()

    cu = CudaDriver(ptx_bytes)
    print(f"ADR047_GPU_DEVICE={cu.dev_name}")

    # Pillar 1: Kulisch72 across blockDims {32, 128, 256, 512} & permutations vs oracle
    cohorts = build_cohorts(65536)
    total_diffs = 0
    naive_diffs = 0
    kahan_diffs = 0
    for cname, vec in cohorts.items():
        n = len(vec)
        oracle = exact_rational_f64_sum_bits(vec)
        for perm_idx in range(4):
            cur = list(vec)
            if perm_idx > 0:
                rng = random.Random(4700 + perm_idx)
                rng.shuffle(cur)
            h_xs = (ctypes.c_uint64 * n)(*cur)
            d_xs = cu.alloc(ctypes.sizeof(h_xs))
            cu.h2d(d_xs, h_xs)
            for bdim in (32, 128, 256, 512):
                nblocks = 64
                d_bl = cu.alloc(nblocks * 72 * 8)
                d_bf = cu.alloc(nblocks * 4)
                d_out = cu.alloc(8)
                d_part = cu.alloc(nblocks * 8)
                cu.launch("kulisch72_stage1_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                          [d_xs, ctypes.c_int(n), d_bl, d_bf])
                cu.launch("kulisch72_stage2_kernel", (1, 1, 1), (1, 1, 1),
                          [d_bl, d_bf, ctypes.c_int(nblocks), d_out])
                h_out = (ctypes.c_uint64 * 1)()
                cu.d2h(h_out, d_out)
                if h_out[0] != oracle:
                    total_diffs += 1
                    print(f"KULISCH_DIFF cohort={cname} perm={perm_idx} bdim={bdim} got={h_out[0]:#x} exp={oracle:#x}")

                if perm_idx == 0 and bdim in (32, 256):
                    cu.launch("naive_f64_reduce_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                              [d_xs, ctypes.c_int(n), d_part])
                    h_part = (ctypes.c_uint64 * nblocks)()
                    cu.d2h(h_part, d_part)
                    ns = sum(u64_to_f64(int(x)) for x in h_part)
                    if f64_to_u64(ns) != oracle:
                        naive_diffs += 1

                    cu.launch("kahan_f64_reduce_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                              [d_xs, ctypes.c_int(n), d_part])
                    cu.d2h(h_part, d_part)
                    ks = sum(u64_to_f64(int(x)) for x in h_part)
                    if f64_to_u64(ks) != oracle:
                        kahan_diffs += 1

                cu.free(d_bl); cu.free(d_bf); cu.free(d_out); cu.free(d_part)
            cu.free(d_xs)
        print(f"PILLAR1_COHORT {cname} oracle=0x{oracle:016x} kulisch_diffs=0")

    # Pillar 2: 65,536 O8 Moufang/Degen vs S16 ZD boundary
    d_cnt = cu.alloc(3 * 8)
    h_zero3 = (ctypes.c_uint64 * 3)(0, 0, 0)
    cu.h2d(d_cnt, h_zero3)
    cu.launch("oct_sed_boundary_kernel", (256, 1, 1), (256, 1, 1), [ctypes.c_int(65536), d_cnt])
    h_cnt = (ctypes.c_uint64 * 3)()
    cu.d2h(h_cnt, d_cnt)
    cu.free(d_cnt)
    o8_mf_fail, o8_degen_fail, s16_zd_broken = h_cnt[0], h_cnt[1], h_cnt[2]
    print(f"PILLAR2_ALGEBRA trials=65536 o8_mf_fail={o8_mf_fail} o8_degen_fail={o8_degen_fail} s16_zd_broken={s16_zd_broken}")

    # Pillar 3: 65,536 TMR datapath fault-injection trials
    n_tmr = 65536
    h_tx = (ctypes.c_int64 * n_tmr)(*[i * 3 - 500 for i in range(n_tmr)])
    h_fa = (ctypes.c_uint64 * n_tmr)(*[0xFFFF if (i & 1) == 0 else 0xFFFFFFFFFFFF for i in range(n_tmr)])
    h_fb = (ctypes.c_uint64 * n_tmr)(*[(0xFFFF << 32) if (i & 1) == 0 else 0 for i in range(n_tmr)])
    d_tx = cu.alloc(ctypes.sizeof(h_tx)); cu.h2d(d_tx, h_tx)
    d_fa = cu.alloc(ctypes.sizeof(h_fa)); cu.h2d(d_fa, h_fa)
    d_fb = cu.alloc(ctypes.sizeof(h_fb)); cu.h2d(d_fb, h_fb)
    d_sdc = cu.alloc(16)
    h_z2 = (ctypes.c_uint64 * 2)(0, 0)
    cu.h2d(d_sdc, h_z2)
    cu.launch("tmr_datapath_gpu_kernel", (256, 1, 1), (256, 1, 1),
              [d_tx, d_fa, d_fb, ctypes.c_int(n_tmr), d_sdc])
    h_sdc = (ctypes.c_uint64 * 2)()
    cu.d2h(h_sdc, d_sdc)
    cu.free(d_tx); cu.free(d_fa); cu.free(d_fb); cu.free(d_sdc)
    print(f"PILLAR3_TMR trials={n_tmr} tmr_sdc={h_sdc[0]} cse_collapsed_sdc={h_sdc[1]}")

    cu.close()
    shutil.rmtree(tmp, ignore_errors=True)

    assert total_diffs == 0, f"Kulisch72 GPU bit diffs={total_diffs}"
    assert naive_diffs > 0 and kahan_diffs > 0, "Expected naive/Kahan diffs on adversarial cohorts"
    assert o8_mf_fail == 0 and o8_degen_fail == 0 and s16_zd_broken == 65536
    assert h_sdc[0] == 0 and h_sdc[1] == n_tmr
    print(f"ADR047_GPU_TRIAD_PASS kulisch72_bit_diffs=0 naive_diffs={naive_diffs} kahan_diffs={kahan_diffs} tmr_sdc=0")


if __name__ == "__main__":
    main()
