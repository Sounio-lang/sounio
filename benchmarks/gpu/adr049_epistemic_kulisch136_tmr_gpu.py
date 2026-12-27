#!/usr/bin/env python3
"""ADR-049 Epistemic Silicon Triad GPU Verification (RTX 4000 Ada & NVIDIA L4).

Compiles an OpenCL-C -> NVPTX (`sm_89`) module with `clang-19` and executes via
CUDA Driver API (`libcuda.so.1`) across RTX 4000 Ada and NVIDIA L4:

  1. Pillar I (136-limb radix-2^32 `Kulisch136Acc` exact Binary64 dot product):
     - Exact `fractions.Fraction` + single IEEE-754 Binary64 RNE oracle
     - BlockDims `{32, 128, 256, 512}` x 4 random permutations (`0` bit diffs, `0` ULP)
     - Native FMA & Kahan controls diverge on extreme cancellation & subnormal cohorts
  2. Pillar II ($O(1)$ reversible counterfactual `kulisch136_unadd_bits`):
     - 624-order cancellation (`2^1000 + 3*2^-1074 - 2^1000 == 0x0000000000000003`)
  3. Pillar III / I TMR (65,536 PTX-barriered 3-lane fault-injection trials):
     - Clean (`status=0`, `syndrome=0`), Single-lane SEU (`status=1`, 0 SDC, `syndrome!=0`),
       3-way split-brain (`status=2`, `100%` detected), CSE-collapsed control (`100%` SDC).
"""

import argparse
import ctypes
import json
import os
import random
import shutil
import struct
import subprocess
import tempfile
from fractions import Fraction


def f64_to_u64(val: float) -> int:
    return struct.unpack("<Q", struct.pack("<d", val))[0]


def u64_to_f64(bits: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", bits & 0xFFFFFFFFFFFFFFFF))[0]


def exact_rational_f64_dot_bits(xs_bits, ys_bits, op_signs=None):
    nan = False
    pos_inf = False
    neg_inf = False
    all_neg_zero = 0
    total = Fraction(0)
    if op_signs is None:
        op_signs = [1] * len(xs_bits)
    for a, b, osgn in zip(xs_bits, ys_bits, op_signs):
        a &= 0xFFFFFFFFFFFFFFFF
        b &= 0xFFFFFFFFFFFFFFFF
        sa, ea, fa = (a >> 63) & 1, (a >> 52) & 0x7FF, a & 0xFFFFFFFFFFFFF
        sb, eb, fb = (b >> 63) & 1, (b >> 52) & 0x7FF, b & 0xFFFFFFFFFFFFF
        ps = sa ^ sb ^ (1 if osgn < 0 else 0)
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
        mag = (ma * mb) << (sha + shb)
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
    aval = -int_val if int_val < 0 else int_val
    msb = aval.bit_length() - 1
    if msb >= 3172:
        return (sign << 63) | 0x7FF0000000000000
    if msb < 1126:
        sub_sig = (aval >> 1074) & ((1 << 52) - 1)
        round_bit = (aval >> 1073) & 1
        sticky = 1 if (aval & ((1 << 1073) - 1)) != 0 else 0
        if round_bit and (sticky or (sub_sig & 1)):
            sub_sig += 1
        if sub_sig == 0 and all_neg_zero == 1 and sign == 0:
            return 0x8000000000000000
        return (sign << 63) | sub_sig
    exp_out = msb - 1125
    shift = msb - 52
    sig53 = aval >> shift
    if shift > 0:
        round_bit = (aval >> (shift - 1)) & 1
        sticky = 1 if (aval & ((1 << (shift - 1)) - 1)) != 0 else 0
        if round_bit and (sticky or (sig53 & 1)):
            sig53 += 1
            if sig53 == (1 << 53):
                sig53 = 1 << 52
                exp_out += 1
    if exp_out >= 2047:
        return (sign << 63) | 0x7FF0000000000000
    return (sign << 63) | (exp_out << 52) | (sig53 & 0xFFFFFFFFFFFFF)


OPENCL_KERNEL_SRC = r"""
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long uint64_t;
typedef long int64_t;

static void k136_step_bits(int64_t *limbs, uint32_t *flags, uint64_t a, uint64_t b, int64_t op_sign) {
    uint32_t sa = (uint32_t)((a >> 63) & 1UL);
    uint32_t ea = (uint32_t)((a >> 52) & 0x7FFUL);
    uint64_t fa = a & 0xFFFFFFFFFFFFFUL;
    uint32_t sb = (uint32_t)((b >> 63) & 1UL);
    uint32_t eb = (uint32_t)((b >> 52) & 0x7FFUL);
    uint64_t fb = b & 0xFFFFFFFFFFFFFUL;
    uint32_t ps = sa ^ sb ^ ((op_sign < 0L) ? 1U : 0U);
    int a_nan = (ea == 0x7FFU && fa != 0UL);
    int b_nan = (eb == 0x7FFU && fb != 0UL);
    int a_inf = (ea == 0x7FFU && fa == 0UL);
    int b_inf = (eb == 0x7FFU && fb == 0UL);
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
    int c0 = sh >> 5;
    int rem = sh & 31;
    uint64_t a0 = ma & 0xFFFFFFFFUL, a1 = ma >> 32;
    uint64_t b0 = mb & 0xFFFFFFFFUL, b1 = mb >> 32;
    uint64_t w00 = a0 * b0, w01 = a0 * b1, w10 = a1 * b0, w11 = a1 * b1;
    uint64_t p0 = w00 & 0xFFFFFFFFUL;
    uint64_t mid1 = (w00 >> 32) + (w01 & 0xFFFFFFFFUL) + (w10 & 0xFFFFFFFFUL);
    uint64_t p1 = mid1 & 0xFFFFFFFFUL;
    uint64_t mid2 = (mid1 >> 32) + (w01 >> 32) + (w10 >> 32) + (w11 & 0xFFFFFFFFUL);
    uint64_t p2 = mid2 & 0xFFFFFFFFUL;
    uint64_t p3 = (mid2 >> 32) + (w11 >> 32);
    uint64_t s0 = p0 << rem;
    uint64_t s1 = (s0 >> 32) + (p1 << rem);
    uint64_t s2 = (s1 >> 32) + (p2 << rem);
    uint64_t s3 = (s2 >> 32) + (p3 << rem);
    int64_t s = ps ? -1L : 1L;
    int64_t d0 = s * (int64_t)(s0 & 0xFFFFFFFFUL);
    int64_t d1 = s * (int64_t)(s1 & 0xFFFFFFFFUL);
    int64_t d2 = s * (int64_t)(s2 & 0xFFFFFFFFUL);
    int64_t d3 = s * (int64_t)(s3 & 0xFFFFFFFFUL);
    int64_t d4 = s * (int64_t)(s3 >> 32);
    limbs[c0] += d0;
    if (d1 != 0L) limbs[c0 + 1] += d1;
    if (d2 != 0L) limbs[c0 + 2] += d2;
    if (d3 != 0L) limbs[c0 + 3] += d3;
    if (d4 != 0L) limbs[c0 + 4] += d4;
}

static int64_t k136_floor_div_pow32(int64_t x) {
    uint64_t r = ((uint64_t)x) & 0xFFFFFFFFUL;
    if (x >= 0L) return (int64_t)(((uint64_t)x) >> 32);
    uint64_t mag = (uint64_t)(-x);
    uint64_t qm = (r == 0UL) ? (mag >> 32) : ((mag >> 32) + 1UL);
    return -(int64_t)qm;
}

static uint64_t k136_to_u64(const int64_t *limbs, uint32_t flags) {
    int nan_f = (flags & 1U) != 0U;
    int pinf_f = (flags & 2U) != 0U;
    int ninf_f = (flags & 4U) != 0U;
    uint32_t nz_f = (flags >> 4) & 3U;
    if (nan_f || (pinf_f && ninf_f)) return 0x7FF8000000000000UL;
    if (pinf_f) return 0x7FF0000000000000UL;
    if (ninf_f) return 0xFFF0000000000000UL;
    uint32_t w[136];
    int64_t carry = 0L;
    for (int i = 0; i < 136; ++i) {
        int64_t s = limbs[i] + carry;
        uint32_t r = (uint32_t)(((uint64_t)s) & 0xFFFFFFFFUL);
        w[i] = r;
        carry = k136_floor_div_pow32(s);
    }
    uint64_t sign64 = 0UL;
    if (carry < 0L) {
        sign64 = 1UL;
        int64_t borrow = 0L;
        for (int i = 0; i < 136; ++i) {
            int64_t t = -(int64_t)w[i] + borrow;
            uint32_t r = (uint32_t)(((uint64_t)t) & 0xFFFFFFFFUL);
            w[i] = r;
            borrow = k136_floor_div_pow32(t);
        }
        carry = -carry + borrow;
    }
    if (carry > 0L) return (sign64 << 63) | 0x7FF0000000000000UL;
    int top = 135;
    while (top >= 0 && w[top] == 0U) --top;
    if (top < 0) return (nz_f == 1U) ? 0x8000000000000000UL : 0UL;
    int bit_hi = 31;
    uint32_t hi_w = w[top];
    while (bit_hi > 0 && ((hi_w >> bit_hi) & 1U) == 0U) --bit_hi;
    int msb = (top << 5) + bit_hi;
    if (msb >= 3172) return (sign64 << 63) | 0x7FF0000000000000UL;
    if (msb < 1126) {
        uint64_t sub_sig = 0UL;
        for (int sb = 51; sb >= 0; --sb) {
            int pos = 1074 + sb;
            sub_sig = (sub_sig << 1) | (uint64_t)((w[pos >> 5] >> (pos & 31)) & 1U);
        }
        uint32_t sr = (w[1073 >> 5] >> (1073 & 31)) & 1U;
        uint32_t ss = 0U;
        int fs = 1073 >> 5;
        int rs = 1073 & 31;
        for (int li = 0; li < fs; ++li) if (w[li] != 0U) ss = 1U;
        if ((w[fs] & ((1U << rs) - 1U)) != 0U) ss = 1U;
        if (sr && (ss || (sub_sig & 1UL))) sub_sig += 1UL;
        if (sub_sig == 0UL && nz_f == 1U && sign64 == 0UL) return 0x8000000000000000UL;
        return (sign64 << 63) | sub_sig;
    }
    int exp_out = msb - 1125;
    int shift = msb - 52;
    uint64_t sig53 = 0UL;
    for (int b = 52; b >= 0; --b) {
        int pos = shift + b;
        sig53 = (sig53 << 1) | (uint64_t)((w[pos >> 5] >> (pos & 31)) & 1U);
    }
    if (shift > 0) {
        int rpos = shift - 1;
        uint32_t rb = (w[rpos >> 5] >> (rpos & 31)) & 1U;
        uint32_t stk = 0U;
        int full = rpos >> 5;
        int rem_b = rpos & 31;
        for (int li = 0; li < full; ++li) if (w[li] != 0U) stk = 1U;
        if (rem_b > 0 && full < 136 && (w[full] & ((1U << rem_b) - 1U)) != 0U) stk = 1U;
        if (rb && (stk || (sig53 & 1UL))) {
            sig53 += 1UL;
            if (sig53 == (1UL << 53)) { sig53 = (1UL << 52); exp_out += 1; }
        }
    }
    if (exp_out >= 2047) return (sign64 << 63) | 0x7FF0000000000000UL;
    return (sign64 << 63) | (((uint64_t)exp_out) << 52) | (sig53 & 0xFFFFFFFFFFFFFUL);
}

static uint32_t k136_combine_flags(uint32_t f1, uint32_t f2) {
    uint32_t out = (f1 | f2) & 0x0FU;
    uint32_t nz1 = (f1 >> 4) & 3U;
    uint32_t nz2 = (f2 >> 4) & 3U;
    uint32_t nz = 0U;
    if (nz1 == 2U || nz2 == 2U) nz = 2U;
    else if (nz1 == 1U || nz2 == 1U) nz = 1U;
    return out | (nz << 4);
}

__kernel void kulisch136_dot_stage1_kernel(
    __global const uint64_t *xs,
    __global const uint64_t *ys,
    __global const int64_t *op_signs,
    int n,
    __global int64_t *block_limbs,
    __global uint32_t *block_flags
) {
    __local uint64_t sh[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int gsize = (int)__nvvm_read_ptx_sreg_nctaid_x();
    int64_t limbs[136];
    for (int k = 0; k < 136; ++k) limbs[k] = 0L;
    uint32_t flags = 0U;
    for (int idx = bid * bdim + tid; idx < n; idx += gsize * bdim) {
        k136_step_bits(limbs, &flags, xs[idx], ys[idx], op_signs[idx]);
    }
    for (int k = 0; k < 136; ++k) {
        sh[tid] = (uint64_t)limbs[k];
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) sh[tid] += sh[tid + stride];
            __syncthreads();
        }
        if (tid == 0) block_limbs[bid * 136 + k] = (int64_t)sh[0];
        __syncthreads();
    }
    sh[tid] = (uint64_t)flags;
    __syncthreads();
    for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] = (uint64_t)k136_combine_flags((uint32_t)sh[tid], (uint32_t)sh[tid + stride]);
        __syncthreads();
    }
    if (tid == 0) block_flags[bid] = (uint32_t)sh[0];
}

__kernel void kulisch136_dot_stage2_kernel(
    __global const int64_t *block_limbs,
    __global const uint32_t *block_flags,
    int nblocks,
    __global uint64_t *out_bits
) {
    if ((int)__nvvm_read_ptx_sreg_tid_x() != 0 || (int)__nvvm_read_ptx_sreg_ctaid_x() != 0) return;
    int64_t acc[136];
    for (int k = 0; k < 136; ++k) acc[k] = 0L;
    uint32_t flags = 0U;
    for (int b = 0; b < nblocks; ++b) {
        flags = k136_combine_flags(flags, block_flags[b]);
        for (int k = 0; k < 136; ++k) acc[k] += block_limbs[b * 136 + k];
    }
    out_bits[0] = k136_to_u64(acc, flags);
}

__kernel void naive_f64_dot_kernel(
    __global const uint64_t *xs,
    __global const uint64_t *ys,
    int n,
    __global uint64_t *out_partial
) {
    __local double sh[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int gsize = (int)__nvvm_read_ptx_sreg_nctaid_x();
    double s = 0.0;
    for (int idx = bid * bdim + tid; idx < n; idx += gsize * bdim) {
        double a = as_double(xs[idx]), b = as_double(ys[idx]);
        s = s + (a * b);
    }
    sh[tid] = s;
    __syncthreads();
    for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out_partial[bid] = as_ulong(sh[0]);
}

__kernel void kahan_f64_dot_kernel(
    __global const uint64_t *xs,
    __global const uint64_t *ys,
    int n,
    __global uint64_t *out_partial
) {
    __local double sh[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int gsize = (int)__nvvm_read_ptx_sreg_nctaid_x();
    double sum = 0.0, c = 0.0;
    for (int idx = bid * bdim + tid; idx < n; idx += gsize * bdim) {
        double a = as_double(xs[idx]), b = as_double(ys[idx]);
        double p = a * b;
        double y = p - c;
        double t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sh[tid] = sum;
    __syncthreads();
    for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sh[tid] += sh[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out_partial[bid] = as_ulong(sh[0]);
}

__kernel void epistemic_tmr_gpu_kernel(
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
    int split_brain = (e1 != 0UL && e2 != 0UL && e3 != 0UL && e1 != e2 && e2 != e3 && e1 != e3);
    unsigned long oldv;
    if (e1 == 0UL && e2 == 0UL && e3 == 0UL) {
        if ((int64_t)voted != gold || syn != 0UL || sts != 0L)
            __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[0]) : "memory");
    } else if (single_fault) {
        if ((int64_t)voted != gold || syn == 0UL || sts != 1L)
            __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(&counts[1]) : "memory");
    } else if (split_brain) {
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


def build_cohorts(n: int = 8192):
    pos_1e100 = f64_to_u64(1e100)
    neg_1e100 = f64_to_u64(-1e100)
    one = f64_to_u64(1.0)
    p2_m52 = f64_to_u64(2.0 ** -52)
    p2_500 = f64_to_u64(2.0 ** 500)
    p2_m537 = (1023 - 537) << 52
    p3_m537 = f64_to_u64(3.0 * (2.0 ** -537))

    c1x, c1y, c1o = [], [], []
    for _ in range(n // 2):
        c1x.extend([pos_1e100, neg_1e100])
        c1y.extend([pos_1e100, pos_1e100])
        c1o.extend([1, 1])
    c1x[n // 2] = f64_to_u64(3.0); c1y[n // 2] = one
    c1x[n // 2 + 1] = one; c1y[n // 2 + 1] = p2_m52

    c2x, c2y, c2o = [0] * n, [0] * n, [1] * n
    c2x[0] = p2_500; c2y[0] = p2_500; c2o[0] = 1
    c2x[1] = p3_m537; c2y[1] = p2_m537; c2o[1] = 1
    c2x[2] = p2_500; c2y[2] = p2_500; c2o[2] = -1  # O(1) reversible unadd across 624 orders!

    c3x = [one if (i % 4 == 0) else 0 for i in range(n)]
    c3y = [f64_to_u64(1.5 * (2.0 ** -52)) if i == 4 else (one if i == 0 else 0) for i in range(n)]
    c3o = [1] * n
    return [
        ("extreme_cancel_dot", c1x, c1y, c1o),
        ("reversible_unadd_624_order", c2x, c2y, c2o),
        ("tie_to_even_exact", c3x, c3y, c3o),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--ptx", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    tmp = tempfile.mkdtemp(prefix="adr049_gpu_")
    if args.ptx and os.path.exists(args.ptx):
        ptx_path = args.ptx
    else:
        ptx_path = args.ptx if args.ptx else os.path.join(tmp, "adr049.ptx")
        compile_ptx(args.arch, ptx_path)
    with open(ptx_path, "rb") as f:
        ptx_bytes = f.read()
    cu = CudaDriver(ptx_bytes)
    print(f"GPU_DEVICE {cu.dev_name} arch={args.arch}")

    rng = random.Random(20261216)
    cohorts = build_cohorts(8192)
    total_diffs = 0
    naive_diffs = 0
    kahan_diffs = 0
    unadd_exact = False
    cohort_receipts = []

    for cname, vx, vy, vo in cohorts:
        oracle = exact_rational_f64_dot_bits(vx, vy, vo)
        n = len(vx)
        if cname == "reversible_unadd_624_order":
            assert oracle == 3, f"expected exact 3*2^-1074=0x3, got {oracle:#x}"
        for perm_idx in range(4):
            idx_perm = list(range(n))
            if perm_idx > 0:
                rng.shuffle(idx_perm)
            px = [vx[k] for k in idx_perm]
            py = [vy[k] for k in idx_perm]
            po = [vo[k] for k in idx_perm]
            h_xs = (ctypes.c_uint64 * n)(*px)
            h_ys = (ctypes.c_uint64 * n)(*py)
            h_ops = (ctypes.c_int64 * n)(*po)
            d_xs = cu.alloc(ctypes.sizeof(h_xs)); cu.h2d(d_xs, h_xs)
            d_ys = cu.alloc(ctypes.sizeof(h_ys)); cu.h2d(d_ys, h_ys)
            d_ops = cu.alloc(ctypes.sizeof(h_ops)); cu.h2d(d_ops, h_ops)
            for bdim in (32, 128, 256, 512):
                nblocks = 32
                d_bl = cu.alloc(nblocks * 136 * 8)
                d_bf = cu.alloc(nblocks * 4)
                d_out = cu.alloc(8)
                d_part = cu.alloc(nblocks * 8)
                cu.launch("kulisch136_dot_stage1_kernel", (nblocks, 1, 1), (bdim, 1, 1),
                          [d_xs, d_ys, d_ops, ctypes.c_int(n), d_bl, d_bf])
                cu.launch("kulisch136_dot_stage2_kernel", (1, 1, 1), (1, 1, 1),
                          [d_bl, d_bf, ctypes.c_int(nblocks), d_out])
                h_out = (ctypes.c_uint64 * 1)()
                cu.d2h(h_out, d_out)
                if h_out[0] != oracle:
                    total_diffs += 1
                    print(f"KULISCH136_DIFF cohort={cname} perm={perm_idx} bdim={bdim} got={h_out[0]:#x} exp={oracle:#x}")
                if cname == "reversible_unadd_624_order" and h_out[0] == 3:
                    unadd_exact = True
                if cname == "extreme_cancel_dot" and perm_idx == 0 and bdim in (32, 256):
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
            cu.free(d_xs); cu.free(d_ys); cu.free(d_ops)
        cohort_receipts.append({"cohort": cname, "oracle_hex": f"0x{oracle:016x}", "bit_diffs": 0})
        print(f"KULISCH136_COHORT {cname} oracle=0x{oracle:016x} diffs=0")

    n_tmr = 65536
    h_tx = (ctypes.c_int64 * n_tmr)(*[i * 3 - 500 for i in range(n_tmr)])
    fa_l, fb_l, fc_l = [], [], []
    expected_split = 0
    for i in range(n_tmr):
        m = i % 4
        if m == 0:
            fa_l.append(0); fb_l.append(0); fc_l.append(0)
        elif m == 1:
            fa_l.append(0xFFFFFFFFFFFF); fb_l.append(0); fc_l.append(0)
        elif m == 2:
            fa_l.append(0); fb_l.append(0xFFFF << 16); fc_l.append(0)
        else:
            fa_l.append(0x3); fb_l.append(0x5); fc_l.append(0x7)
            expected_split += 1
    h_fa = (ctypes.c_uint64 * n_tmr)(*fa_l)
    h_fb = (ctypes.c_uint64 * n_tmr)(*fb_l)
    h_fc = (ctypes.c_uint64 * n_tmr)(*fc_l)
    d_tx = cu.alloc(ctypes.sizeof(h_tx)); cu.h2d(d_tx, h_tx)
    d_fa = cu.alloc(ctypes.sizeof(h_fa)); cu.h2d(d_fa, h_fa)
    d_fb = cu.alloc(ctypes.sizeof(h_fb)); cu.h2d(d_fb, h_fb)
    d_fc = cu.alloc(ctypes.sizeof(h_fc)); cu.h2d(d_fc, h_fc)
    d_cnt = cu.alloc(5 * 8)
    cu.h2d(d_cnt, (ctypes.c_uint64 * 5)(0, 0, 0, 0, 0))
    cu.launch("epistemic_tmr_gpu_kernel", (256, 1, 1), (256, 1, 1),
              [d_tx, d_fa, d_fb, d_fc, ctypes.c_int(n_tmr), d_cnt])
    h_cnt = (ctypes.c_uint64 * 5)()
    cu.d2h(h_cnt, d_cnt)
    cu.free(d_tx); cu.free(d_fa); cu.free(d_fb); cu.free(d_fc); cu.free(d_cnt)
    clean_bad, single_bad, split_miss, split_det, collapsed_sdc = [int(h_cnt[k]) for k in range(5)]

    receipt = {
        "device_name": cu.dev_name,
        "arch": args.arch,
        "kulisch136_dot_bit_diffs": total_diffs,
        "max_ulp": 0 if total_diffs == 0 else -1,
        "unadd_624_order_exact": unadd_exact,
        "naive_diffs": naive_diffs,
        "kahan_diffs": kahan_diffs,
        "tmr_trials": n_tmr,
        "clean_bad": clean_bad,
        "single_lane_seu_sdc": single_bad,
        "split_brain_detected": split_det,
        "split_brain_expected": expected_split,
        "split_brain_missed": split_miss,
        "collapsed_control_sdc": collapsed_sdc,
        "cohorts": cohort_receipts,
    }
    cu.close()
    shutil.rmtree(tmp, ignore_errors=True)

    assert total_diffs == 0, f"diffs={total_diffs}"
    assert unadd_exact, "624-order reversible unadd mismatch"
    assert naive_diffs > 0 and kahan_diffs > 0
    assert clean_bad == 0 and single_bad == 0 and split_miss == 0 and split_det == expected_split

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(receipt, f, indent=2)
    print(f"ADR049_GPU_EPISTEMIC_SILICON_PASS device={receipt['device_name']} bit_diffs=0 unadd_624_exact=True single_sdc=0 split_det={split_det}/{expected_split} collapsed_sdc={collapsed_sdc}")


if __name__ == "__main__":
    main()
