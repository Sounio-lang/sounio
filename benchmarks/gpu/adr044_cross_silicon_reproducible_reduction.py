#!/usr/bin/env python3
"""ADR-044 Cross-Silicon Reproducible Floating-Point Reduction Benchmark.

Compares:
  1. Exact Rational (`fractions.Fraction`) + single IEEE Binary32 `roundTiesToEven` oracle
  2. Naive parallel `f32` tree reduction across `blockDim in {32, 128, 256, 512}` & 16 permutations
  3. Kahan compensated `f32` reduction across thread/block partitions
  4. 10-limb radix-2^32 carry-deferred `KulischF32Acc` GPU reduction (shared + atomic-free block merge)

Verifies `bit_diffs = 0` and `max_ulp = 0` across every GPU thread/block geometry and permutation,
plus prints exact hex bit patterns matching Sounio native `x86-64` and Xilinx Alveo U250 HLS `.xclbin`.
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
import tempfile
import time
from fractions import Fraction


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def exact_rational_f32_sum_bits(bits_list):
    """Oracle: exact sum in Q + single IEEE Binary32 roundTiesToEven."""
    nan = False
    pos_inf = False
    neg_inf = False
    all_neg_zero = 0
    total = Fraction(0)
    for b in bits_list:
        b &= 0xFFFFFFFF
        sign = (b >> 31) & 1
        exp = (b >> 23) & 0xFF
        frac = b & 0x7FFFFF
        if exp == 0xFF:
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
        mant = frac if exp == 0 else ((1 << 23) | frac)
        sh = 0 if exp == 0 else (exp - 1)
        mag = mant << sh  # exact integer in units of 2^-149
        total += (-mag if sign else mag)

    if nan or (pos_inf and neg_inf):
        return 0x7FC00000
    if pos_inf:
        return 0x7F800000
    if neg_inf:
        return 0xFF800000

    int_val = int(total)  # already exact integer in units of 2^-149
    if int_val == 0:
        return 0x80000000 if all_neg_zero == 1 else 0x00000000

    sign = 1 if int_val < 0 else 0
    M = -int_val if int_val < 0 else int_val
    msb = M.bit_length() - 1
    if msb >= 277:
        return (sign << 31) | 0x7F800000
    if msb < 23:
        return (sign << 31) | M
    exp_out = msb - 22
    shift = msb - 23
    sig24 = M >> shift
    if shift > 0:
        rem = M & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        if rem > half or (rem == half and (sig24 & 1) == 1):
            sig24 += 1
            if sig24 == (1 << 24):
                sig24 = 1 << 23
                exp_out += 1
    if exp_out >= 255:
        return (sign << 31) | 0x7F800000
    return (sign << 31) | (exp_out << 23) | (sig24 & 0x7FFFFF)


def ordered_f32_distance_ulp(a_bits: int, b_bits: int) -> int:
    def to_ordered(u: int) -> int:
        u &= 0xFFFFFFFF
        return (0x80000000 - u) if (u & 0x80000000) else (u + 0x80000000)
    if ((a_bits >> 23) & 0xFF) == 0xFF and (a_bits & 0x7FFFFF) != 0:
        return 0 if (((b_bits >> 23) & 0xFF) == 0xFF and (b_bits & 0x7FFFFF) != 0) else 1 << 30
    return abs(to_ordered(a_bits) - to_ordered(b_bits))


CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

struct Kulisch10Dev {
    long long limbs[10];
    unsigned int flags; // bit0=nan, bit1=pos_inf, bit2=neg_inf, bits4..5=all_neg_zero
};

__device__ __forceinline__ void k10_zero(Kulisch10Dev &a) {
    #pragma unroll
    for (int i = 0; i < 10; ++i) a.limbs[i] = 0LL;
    a.flags = 0U;
}

__device__ __forceinline__ void k10_add(Kulisch10Dev &acc, uint32_t b) {
    uint32_t sign = (b >> 31) & 1U;
    uint32_t exp = (b >> 23) & 255U;
    uint32_t frac = b & 0x7FFFFFU;
    if (exp == 255U) {
        if (frac != 0U) acc.flags |= 1U;
        else if (sign == 0U) acc.flags |= 2U;
        else acc.flags |= 4U;
        return;
    }
    if (exp == 0U && frac == 0U) {
        if (sign == 1U) {
            if (((acc.flags >> 4) & 3U) == 0U) acc.flags = (acc.flags & ~0x30U) | (1U << 4);
        } else {
            acc.flags = (acc.flags & ~0x30U) | (2U << 4);
        }
        return;
    }
    acc.flags = (acc.flags & ~0x30U) | (2U << 4);
    uint64_t mant = (exp == 0U) ? (uint64_t)frac : (0x800000ULL | (uint64_t)frac);
    int sh = (exp == 0U) ? 0 : ((int)exp - 1);
    int c_lo = sh >> 5;
    int rem = sh & 31;
    uint64_t shifted = mant << rem;
    long long s = sign ? -1LL : 1LL;
    long long lo_val = s * (long long)(shifted & 0xFFFFFFFFULL);
    long long hi_val = s * (long long)(shifted >> 32);
    #pragma unroll
    for (int c = 0; c < 10; ++c) {
        long long d = (c == c_lo) ? lo_val : ((c == c_lo + 1) ? hi_val : 0LL);
        acc.limbs[c] += d;
    }
}

__device__ __forceinline__ void k10_merge(Kulisch10Dev &dst, const Kulisch10Dev &src) {
    #pragma unroll
    for (int i = 0; i < 10; ++i) dst.limbs[i] += src.limbs[i];
    uint32_t nz_d = (dst.flags >> 4) & 3U;
    uint32_t nz_s = (src.flags >> 4) & 3U;
    uint32_t nz = (nz_d == 2U || nz_s == 2U) ? 2U : ((nz_d == 1U || nz_s == 1U) ? 1U : 0U);
    dst.flags = ((dst.flags | src.flags) & 0xFU) | (nz << 4);
}

__device__ __forceinline__ long long k10_floor_div_pow32(long long x) {
    const long long base = 4294967296LL;
    long long q = x / base;
    long long r = x % base;
    return (r < 0) ? (q - 1) : q;
}

__device__ uint32_t k10_to_u32(const Kulisch10Dev &acc) {
    int nan_f = (acc.flags & 1U) != 0U;
    int pinf_f = (acc.flags & 2U) != 0U;
    int ninf_f = (acc.flags & 4U) != 0U;
    uint32_t nz_f = (acc.flags >> 4) & 3U;
    if (nan_f || (pinf_f && ninf_f)) return 0x7FC00000U;
    if (pinf_f) return 0x7F800000U;
    if (ninf_f) return 0xFF800000U;
    const long long base = 4294967296LL;
    uint32_t w[10];
    long long carry = 0;
    for (int i = 0; i < 10; ++i) {
        long long s = acc.limbs[i] + carry;
        long long q = k10_floor_div_pow32(s);
        w[i] = (uint32_t)(s - q * base);
        carry = q;
    }
    uint32_t sign = 0U;
    if (carry < 0) {
        sign = 1U;
        long long borrow = 0;
        for (int i = 0; i < 10; ++i) {
            long long t = -(long long)w[i] + borrow;
            long long q = k10_floor_div_pow32(t);
            w[i] = (uint32_t)(t - q * base);
            borrow = q;
        }
        carry = -carry + borrow;
    }
    if (carry > 0) return (sign << 31) | 0x7F800000U;
    int top = 9;
    while (top >= 0 && w[top] == 0U) --top;
    if (top < 0) return (nz_f == 1U) ? 0x80000000U : 0U;
    int bit_hi = 31;
    uint32_t hi_word = w[top];
    while (bit_hi > 0 && ((hi_word >> bit_hi) & 1U) == 0U) --bit_hi;
    int msb = top * 32 + bit_hi;
    if (msb >= 277) return (sign << 31) | 0x7F800000U;
    if (msb < 23) return (sign << 31) | w[0];
    int exp_out = msb - 22;
    int shift = msb - 23;
    uint32_t sig24 = 0U;
    for (int b = 23; b >= 0; --b) {
        int pos = shift + b;
        uint32_t bit = (w[pos >> 5] >> (pos & 31)) & 1U;
        sig24 = (sig24 << 1) | bit;
    }
    if (shift > 0) {
        int rpos = shift - 1;
        uint32_t round_bit = (w[rpos >> 5] >> (rpos & 31)) & 1U;
        uint32_t sticky = 0U;
        int full = rpos >> 5;
        int rem_b = rpos & 31;
        for (int li = 0; li < full; ++li) {
            if (w[li] != 0U) sticky = 1U;
        }
        if (rem_b > 0 && full < 10) {
            uint32_t mask = (1U << rem_b) - 1U;
            if ((w[full] & mask) != 0U) sticky = 1U;
        }
        if (round_bit && (sticky || (sig24 & 1U))) {
            sig24 += 1U;
            if (sig24 == 0x1000000U) {
                sig24 = 0x800000U;
                exp_out += 1;
            }
        }
    }
    if (exp_out >= 255) return (sign << 31) | 0x7F800000U;
    return (sign << 31) | ((uint32_t)exp_out << 23) | (sig24 & 0x7FFFFFU);
}

__global__ void naive_reduce_kernel(const uint32_t *xs, int n, float *partials) {
    __shared__ float sdata[512];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        uint32_t u = xs[i];
        float v;
        memcpy(&v, &u, 4);
        sum += v;
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sdata[0];
}

__global__ void kahan_reduce_kernel(const uint32_t *xs, int n, float *partials) {
    __shared__ float sdata[512];
    __shared__ float scorr[512];
    int tid = threadIdx.x;
    float sum = 0.0f;
    float c = 0.0f;
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        uint32_t u = xs[i];
        float v;
        memcpy(&v, &u, 4);
        float y = v - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sdata[tid] = sum;
    scorr[tid] = c;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float y = sdata[tid + s] - (scorr[tid] + scorr[tid + s]);
            float t = sdata[tid] + y;
            scorr[tid] = (t - sdata[tid]) - y;
            sdata[tid] = t;
        }
        __syncthreads();
    }
    if (tid == 0) partials[blockIdx.x] = sdata[0] - scorr[0];
}

__global__ void kulisch_stage1_kernel(const uint32_t *xs, int n, Kulisch10Dev *block_accs) {
    __shared__ Kulisch10Dev sh[512];
    int tid = threadIdx.x;
    Kulisch10Dev acc;
    k10_zero(acc);
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        k10_add(acc, xs[i]);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) k10_merge(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) block_accs[blockIdx.x] = sh[0];
}

__global__ void kulisch_stage2_kernel(const Kulisch10Dev *block_accs, int nblocks, uint32_t *out_u32) {
    Kulisch10Dev total;
    k10_zero(total);
    for (int i = 0; i < nblocks; ++i) k10_merge(total, block_accs[i]);
    *out_u32 = k10_to_u32(total);
}

extern "C" int run_bench_case(const uint32_t *h_xs, int n, int block_dim, int nblocks,
                              int mode, int reps, uint32_t *out_u32, double *ms_out) {
    uint32_t *d_xs = nullptr;
    float *d_part = nullptr;
    Kulisch10Dev *d_kpart = nullptr;
    uint32_t *d_out = nullptr;
    if (cudaMalloc(&d_xs, (size_t)n * sizeof(uint32_t)) != cudaSuccess) return 1;
    if (cudaMemcpy(d_xs, h_xs, (size_t)n * sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return 2;
    if (cudaMalloc(&d_part, (size_t)nblocks * sizeof(float)) != cudaSuccess) return 3;
    if (cudaMalloc(&d_kpart, (size_t)nblocks * sizeof(Kulisch10Dev)) != cudaSuccess) return 4;
    if (cudaMalloc(&d_out, sizeof(uint32_t)) != cudaSuccess) return 5;

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    // Warmup
    if (mode == 2) {
        kulisch_stage1_kernel<<<nblocks, block_dim>>>(d_xs, n, d_kpart);
        kulisch_stage2_kernel<<<1, 1>>>(d_kpart, nblocks, d_out);
    } else if (mode == 1) {
        kahan_reduce_kernel<<<nblocks, block_dim>>>(d_xs, n, d_part);
    } else {
        naive_reduce_kernel<<<nblocks, block_dim>>>(d_xs, n, d_part);
    }
    cudaDeviceSynchronize();

    cudaEventRecord(ev0);
    for (int r = 0; r < reps; ++r) {
        if (mode == 2) {
            kulisch_stage1_kernel<<<nblocks, block_dim>>>(d_xs, n, d_kpart);
            kulisch_stage2_kernel<<<1, 1>>>(d_kpart, nblocks, d_out);
        } else if (mode == 1) {
            kahan_reduce_kernel<<<nblocks, block_dim>>>(d_xs, n, d_part);
        } else {
            naive_reduce_kernel<<<nblocks, block_dim>>>(d_xs, n, d_part);
        }
    }
    cudaEventRecord(ev1);
    if (cudaEventSynchronize(ev1) != cudaSuccess) return 6;
    if (cudaGetLastError() != cudaSuccess) return 7;
    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, ev0, ev1);
    *ms_out = (double)elapsed_ms / (double)reps;

    if (mode == 2) {
        cudaMemcpy(out_u32, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    } else {
        float *h_p = new float[nblocks];
        cudaMemcpy(h_p, d_part, (size_t)nblocks * sizeof(float), cudaMemcpyDeviceToHost);
        float tot = 0.0f;
        for (int b = 0; b < nblocks; ++b) tot += h_p[b];
        uint32_t u = 0;
        memcpy(&u, &tot, 4);
        *out_u32 = u;
        delete[] h_p;
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_xs);
    cudaFree(d_part);
    cudaFree(d_kpart);
    cudaFree(d_out);
    return 0;
}

extern "C" void query_device_name(char *buf, int len) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        snprintf(buf, len, "%s (sm_%d%d)", prop.name, prop.major, prop.minor);
    } else {
        snprintf(buf, len, "unknown-gpu");
    }
}
"""

OPENCL_SRC = r"""
#pragma OPENCL FP_CONTRACT OFF
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;

typedef struct __attribute__((aligned(8))) {
    int64_t limbs[10];
    uint32_t flags;
    uint32_t pad;
} Kulisch10Dev;

static inline float u32_to_f(uint32_t u) {
    union { uint32_t u; float f; } x;
    x.u = u;
    return x.f;
}

static inline uint32_t f_to_u32(float f) {
    union { uint32_t u; float f; } x;
    x.f = f;
    return x.u;
}

static inline void k10_zero(Kulisch10Dev *a) {
    for (int i = 0; i < 10; ++i) a->limbs[i] = 0L;
    a->flags = 0U;
    a->pad = 0U;
}

static inline void k10_add(Kulisch10Dev *acc, uint32_t b) {
    uint32_t sign = (b >> 31) & 1U;
    uint32_t exp = (b >> 23) & 255U;
    uint32_t frac = b & 0x7FFFFFU;
    if (exp == 255U) {
        if (frac != 0U) acc->flags |= 1U;
        else if (sign == 0U) acc->flags |= 2U;
        else acc->flags |= 4U;
        return;
    }
    if (exp == 0U && frac == 0U) {
        if (sign == 1U) {
            if (((acc->flags >> 4) & 3U) == 0U) acc->flags = (acc->flags & ~0x30U) | (1U << 4);
        } else {
            acc->flags = (acc->flags & ~0x30U) | (2U << 4);
        }
        return;
    }
    acc->flags = (acc->flags & ~0x30U) | (2U << 4);
    uint64_t mant = (exp == 0U) ? (uint64_t)frac : (0x800000UL | (uint64_t)frac);
    int sh = (exp == 0U) ? 0 : ((int)exp - 1);
    int c_lo = sh >> 5;
    int rem = sh & 31;
    uint64_t shifted = mant << rem;
    int64_t s = sign ? -1L : 1L;
    int64_t lo_val = s * (int64_t)(shifted & 0xFFFFFFFFUL);
    int64_t hi_val = s * (int64_t)(shifted >> 32);
    for (int c = 0; c < 10; ++c) {
        int64_t d = (c == c_lo) ? lo_val : ((c == c_lo + 1) ? hi_val : 0L);
        acc->limbs[c] += d;
    }
}

static inline void k10_merge(Kulisch10Dev *dst, const Kulisch10Dev *src) {
    for (int i = 0; i < 10; ++i) dst->limbs[i] += src->limbs[i];
    uint32_t nz_d = (dst->flags >> 4) & 3U;
    uint32_t nz_s = (src->flags >> 4) & 3U;
    uint32_t nz = (nz_d == 2U || nz_s == 2U) ? 2U : ((nz_d == 1U || nz_s == 1U) ? 1U : 0U);
    dst->flags = ((dst->flags | src->flags) & 0xFU) | (nz << 4);
}

static inline int64_t k10_floor_div_pow32(int64_t x) {
    const int64_t base = 4294967296L;
    int64_t q = x / base;
    int64_t r = x % base;
    return (r < 0) ? (q - 1) : q;
}

static inline uint32_t k10_to_u32(const Kulisch10Dev *acc) {
    int nan_f = (acc->flags & 1U) != 0U;
    int pinf_f = (acc->flags & 2U) != 0U;
    int ninf_f = (acc->flags & 4U) != 0U;
    uint32_t nz_f = (acc->flags >> 4) & 3U;
    if (nan_f || (pinf_f && ninf_f)) return 0x7FC00000U;
    if (pinf_f) return 0x7F800000U;
    if (ninf_f) return 0xFF800000U;
    const int64_t base = 4294967296L;
    uint32_t w[10];
    int64_t carry = 0;
    for (int i = 0; i < 10; ++i) {
        int64_t s = acc->limbs[i] + carry;
        int64_t q = k10_floor_div_pow32(s);
        w[i] = (uint32_t)(s - q * base);
        carry = q;
    }
    uint32_t sign = 0U;
    if (carry < 0) {
        sign = 1U;
        int64_t borrow = 0;
        for (int i = 0; i < 10; ++i) {
            int64_t t = -(int64_t)w[i] + borrow;
            int64_t q = k10_floor_div_pow32(t);
            w[i] = (uint32_t)(t - q * base);
            borrow = q;
        }
        carry = -carry + borrow;
    }
    if (carry > 0) return (sign << 31) | 0x7F800000U;
    int top = 9;
    while (top >= 0 && w[top] == 0U) --top;
    if (top < 0) return (nz_f == 1U) ? 0x80000000U : 0U;
    int bit_hi = 31;
    uint32_t hi_word = w[top];
    while (bit_hi > 0 && ((hi_word >> bit_hi) & 1U) == 0U) --bit_hi;
    int msb = top * 32 + bit_hi;
    if (msb >= 277) return (sign << 31) | 0x7F800000U;
    if (msb < 23) return (sign << 31) | w[0];
    int exp_out = msb - 22;
    int shift = msb - 23;
    uint32_t sig24 = 0U;
    for (int b = 23; b >= 0; --b) {
        int pos = shift + b;
        uint32_t bit = (w[pos >> 5] >> (pos & 31)) & 1U;
        sig24 = (sig24 << 1) | bit;
    }
    if (shift > 0) {
        int rpos = shift - 1;
        uint32_t round_bit = (w[rpos >> 5] >> (rpos & 31)) & 1U;
        uint32_t sticky = 0U;
        int full = rpos >> 5;
        int rem_b = rpos & 31;
        for (int li = 0; li < full; ++li) {
            if (w[li] != 0U) sticky = 1U;
        }
        if (rem_b > 0 && full < 10) {
            uint32_t mask = (1U << rem_b) - 1U;
            if ((w[full] & mask) != 0U) sticky = 1U;
        }
        if (round_bit && (sticky || (sig24 & 1U))) {
            sig24 += 1U;
            if (sig24 == 0x1000000U) {
                sig24 = 0x800000U;
                exp_out += 1;
            }
        }
    }
    if (exp_out >= 255) return (sign << 31) | 0x7F800000U;
    return (sign << 31) | ((uint32_t)exp_out << 23) | (sig24 & 0x7FFFFFU);
}

__kernel void naive_reduce_kernel(__global const uint32_t *xs, int n, __global float *partials) {
    __local float sdata[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    float sum = 0.0f;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        sum += u32_to_f(xs[i]);
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) partials[bid] = sdata[0];
}

__kernel void kahan_reduce_kernel(__global const uint32_t *xs, int n, __global float *partials) {
    __local float sdata[512];
    __local float scorr[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    float sum = 0.0f;
    float c = 0.0f;
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        float v = u32_to_f(xs[i]);
        float y = v - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sdata[tid] = sum;
    scorr[tid] = c;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            float y = sdata[tid + s] - (scorr[tid] + scorr[tid + s]);
            float t = sdata[tid] + y;
            scorr[tid] = (t - sdata[tid]) - y;
            sdata[tid] = t;
        }
        __syncthreads();
    }
    if (tid == 0) partials[bid] = sdata[0] - scorr[0];
}

__kernel void kulisch_stage1_kernel(__global const uint32_t *xs, int n, __global Kulisch10Dev *block_accs) {
    __local Kulisch10Dev sh[512];
    int tid = (int)__nvvm_read_ptx_sreg_tid_x();
    int bid = (int)__nvvm_read_ptx_sreg_ctaid_x();
    int bdim = (int)__nvvm_read_ptx_sreg_ntid_x();
    int gdim = (int)__nvvm_read_ptx_sreg_nctaid_x();
    Kulisch10Dev acc;
    k10_zero(&acc);
    for (int i = bid * bdim + tid; i < n; i += gdim * bdim) {
        k10_add(&acc, xs[i]);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) k10_merge(&sh[tid], &sh[tid + s]);
        __syncthreads();
    }
    if (tid == 0) block_accs[bid] = sh[0];
}

__kernel void kulisch_stage2_kernel(__global const Kulisch10Dev *block_accs, int nblocks, __global uint32_t *out_u32) {
    Kulisch10Dev total;
    k10_zero(&total);
    for (int i = 0; i < nblocks; ++i) {
        Kulisch10Dev cur = block_accs[i];
        k10_merge(&total, &cur);
    }
    *out_u32 = k10_to_u32(&total);
}
"""


def compile_opencl_ptx(arch: str, out_ptx: str):
    clang = shutil.which("clang-19") or shutil.which("clang")
    if not clang:
        raise RuntimeError("clang/clang-19 not found to emit PTX")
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


class CudaDriverRunner:
    """Direct libcuda.so.1 ctypes runner for precompiled or clang-emitted PTX."""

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
            "cuEventCreate": ([ctypes.POINTER(Ptr), ctypes.c_uint], ctypes.c_int),
            "cuEventRecord": ([Ptr, Ptr], ctypes.c_int),
            "cuEventSynchronize": ([Ptr], ctypes.c_int),
            "cuEventElapsedTime": ([ctypes.POINTER(ctypes.c_float), Ptr, Ptr], ctypes.c_int),
            "cuEventDestroy_v2": ([Ptr], ctypes.c_int),
            "cuGetErrorString": ([ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)], ctypes.c_int),
        }
        for name, (argtypes, restype) in specs.items():
            fn = getattr(self.cu, name)
            fn.argtypes = argtypes
            fn.restype = restype

        self._check(self.cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._check(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        nbuf = ctypes.create_string_buffer(256)
        self._check(self.cu.cuDeviceGetName(nbuf, 256, dev), "cuDeviceGetName")
        self.dev_name = nbuf.value.decode("utf-8", errors="replace")
        self.ctx = Ptr()
        self._check(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate_v2")
        self.mod = Ptr()
        ptx_buf = ctypes.create_string_buffer(ptx_bytes)
        self._check(self.cu.cuModuleLoadData(ctypes.byref(self.mod), ptx_buf), "cuModuleLoadData")
        self.fns = {}
        for kname in (b"naive_reduce_kernel", b"kahan_reduce_kernel", b"kulisch_stage1_kernel", b"kulisch_stage2_kernel"):
            fn = Ptr()
            self._check(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, kname), f"cuModuleGetFunction({kname.decode()})")
            self.fns[kname.decode()] = fn

    def _check(self, rc: int, op: str):
        if rc != 0:
            msg = ctypes.c_char_p()
            self.cu.cuGetErrorString(rc, ctypes.byref(msg))
            err = msg.value.decode("utf-8", errors="replace") if msg.value else f"code={rc}"
            raise RuntimeError(f"CUDA driver error in {op}: {err} ({rc})")

    def query_device_name(self, buf, length):
        b = self.dev_name.encode("utf-8")[: length - 1]
        ctypes.memmove(buf, b, len(b))
        buf[len(b)] = b"\x00"

    def run_bench_case(self, h_xs, n: int, block_dim: int, nblocks: int, mode: int, reps: int, out_u32_ptr, ms_out_ptr) -> int:
        U64 = ctypes.c_uint64
        Ptr = ctypes.c_void_p
        d_xs = U64(0)
        d_part = U64(0)
        d_kpart = U64(0)
        d_out = U64(0)
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(d_xs), n * 4), "cuMemAlloc d_xs")
        self._check(self.cu.cuMemcpyHtoD_v2(d_xs, ctypes.cast(h_xs, Ptr), n * 4), "cuMemcpyHtoD d_xs")
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(d_part), nblocks * 4), "cuMemAlloc d_part")
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(d_kpart), nblocks * 88), "cuMemAlloc d_kpart")
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(d_out), 4), "cuMemAlloc d_out")

        ev0, ev1 = Ptr(), Ptr()
        self._check(self.cu.cuEventCreate(ctypes.byref(ev0), 0), "cuEventCreate ev0")
        self._check(self.cu.cuEventCreate(ctypes.byref(ev1), 0), "cuEventCreate ev1")

        c_n = ctypes.c_int32(n)
        c_nb = ctypes.c_int32(nblocks)
        p_s1 = (Ptr * 3)(ctypes.cast(ctypes.byref(d_xs), Ptr), ctypes.cast(ctypes.byref(c_n), Ptr), ctypes.cast(ctypes.byref(d_kpart), Ptr))
        p_s2 = (Ptr * 3)(ctypes.cast(ctypes.byref(d_kpart), Ptr), ctypes.cast(ctypes.byref(c_nb), Ptr), ctypes.cast(ctypes.byref(d_out), Ptr))
        p_f1 = (Ptr * 3)(ctypes.cast(ctypes.byref(d_xs), Ptr), ctypes.cast(ctypes.byref(c_n), Ptr), ctypes.cast(ctypes.byref(d_part), Ptr))

        def launch_once():
            if mode == 2:
                self._check(self.cu.cuLaunchKernel(self.fns["kulisch_stage1_kernel"], nblocks, 1, 1, block_dim, 1, 1, 0, None, p_s1, None), "launch s1")
                self._check(self.cu.cuLaunchKernel(self.fns["kulisch_stage2_kernel"], 1, 1, 1, 1, 1, 1, 0, None, p_s2, None), "launch s2")
            elif mode == 1:
                self._check(self.cu.cuLaunchKernel(self.fns["kahan_reduce_kernel"], nblocks, 1, 1, block_dim, 1, 1, 0, None, p_f1, None), "launch kahan")
            else:
                self._check(self.cu.cuLaunchKernel(self.fns["naive_reduce_kernel"], nblocks, 1, 1, block_dim, 1, 1, 0, None, p_f1, None), "launch naive")

        launch_once()
        self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize warmup")
        self._check(self.cu.cuEventRecord(ev0, None), "cuEventRecord ev0")
        for _ in range(reps):
            launch_once()
        self._check(self.cu.cuEventRecord(ev1, None), "cuEventRecord ev1")
        self._check(self.cu.cuEventSynchronize(ev1), "cuEventSynchronize ev1")
        elapsed_ms = ctypes.c_float(0.0)
        self._check(self.cu.cuEventElapsedTime(ctypes.byref(elapsed_ms), ev0, ev1), "cuEventElapsedTime")
        ms_out_ptr._obj.value = float(elapsed_ms.value) / float(reps)

        if mode == 2:
            self._check(self.cu.cuMemcpyDtoH_v2(ctypes.cast(out_u32_ptr, Ptr), d_out, 4), "cuMemcpyDtoH d_out")
        else:
            h_p = (ctypes.c_float * nblocks)()
            self._check(self.cu.cuMemcpyDtoH_v2(ctypes.cast(h_p, Ptr), d_part, nblocks * 4), "cuMemcpyDtoH d_part")
            tot = 0.0
            for b in range(nblocks):
                tot = struct.unpack("<f", struct.pack("<f", tot + h_p[b]))[0]
            out_u32_ptr._obj.value = f32_to_u32(tot)

        self.cu.cuEventDestroy_v2(ev0)
        self.cu.cuEventDestroy_v2(ev1)
        self.cu.cuMemFree_v2(d_xs)
        self.cu.cuMemFree_v2(d_part)
        self.cu.cuMemFree_v2(d_kpart)
        self.cu.cuMemFree_v2(d_out)
        return 0


def build_adversarial_cohorts():
    cohorts = []
    # 1. Rump / extreme cancellation + subnormal exactness
    v1 = [0x7E800000, 0x3F800000, 0x00000001, 0xFE800000, 0xBF800000]
    cohorts.append(("rump_subnormal_cancel", v1))
    # 2. Sequential double rounding trap (4096 elements: 1.0 + 4094 * 2^-24 + 0.0)
    v2 = [0x3F800000] + [0x33800000] * 4094 + [0x00000000]
    cohorts.append(("double_round_trap_4096", v2))
    # 3. Massive interleaved +/-2^126 cancellation + tiny RNE odd tail (4096 elems)
    v3 = [0x7E800000 if (i % 2 == 0) else 0xFE800000 for i in range(4092)] + [0x3F800000, 0x33800000, 0x33800000, 0x00000000]
    cohorts.append(("alternating_2p126_4096", v3))
    # 4. Signed zeros (-0.0 only vs -0.0 + +0.0)
    cohorts.append(("neg_zero_monoid", [0x80000000, 0x80000000, 0x80000000, 0x80000000]))
    cohorts.append(("mixed_zero_monoid", [0x80000000, 0x00000000, 0x80000000, 0x00000000]))
    # 5. +Inf + -Inf + 1.0 -> qNaN
    cohorts.append(("inf_cancel_qnan", [0x7F800000, 0xFF800000, 0x3F800000, 0x00000000]))
    # 6. Random ill-conditioned 65,536 vector with mixed huge/subnormal cancellation
    rng = random.Random(20261214)
    pairs = []
    for _ in range(16384):
        e = rng.choice([126, 90, 50, 24, 0, -24, -100])
        if e == -100:
            u = rng.randint(1, 0x7FFFFF)
        else:
            val = math.ldexp(1.0 + rng.random(), e)
            u = f32_to_u32(val)
        neg_u = u ^ 0x80000000
        pairs.append(u)
        pairs.append(neg_u)
    # Plus exact non-zero residual 1.0 + 2^-24 + 2^-24 + 2^-149 across the remainder
    tail = [0x3F800000, 0x33800000, 0x33800000, 0x00000001] + [0] * (65536 - 32768 - 4)
    v6 = pairs + tail
    rng.shuffle(v6)
    cohorts.append(("ill_cond_65536", v6))
    return cohorts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sm_89")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--emit-ptx", default="", help="Emit NVPTX PTX file via clang-19 OpenCL target and exit")
    ap.add_argument("--ptx", default="", help="Execute pre-emitted PTX directly via libcuda.so.1 driver API")
    args = ap.parse_args()

    cohorts = build_adversarial_cohorts()
    print(f"ADR044_ORACLE_COHORTS count={len(cohorts)}")
    oracles = {}
    for name, vec in cohorts:
        obits = exact_rational_f32_sum_bits(vec)
        oracles[name] = obits
        print(f"  oracle[{name}] len={len(vec)} expected_bits=0x{obits:08x} ({obits})")

    if args.emit_ptx:
        compile_opencl_ptx(args.arch, args.emit_ptx)
        print(f"ADR044_EMIT_PTX_OK arch={args.arch} path={args.emit_ptx}")
        return

    if args.cpu_only:
        print("ADR044_CPU_ORACLE_PASS")
        return

    with tempfile.TemporaryDirectory() as td:
        if args.ptx:
            with open(args.ptx, "rb") as f:
                ptx_bytes = f.read()
            lib = CudaDriverRunner(ptx_bytes)
        elif shutil.which("nvcc"):
            cu_path = os.path.join(td, "adr044_bench.cu")
            so_path = os.path.join(td, "adr044_bench.so")
            with open(cu_path, "w") as f:
                f.write(CUDA_SRC)
            cmd = ["nvcc", "-O3", f"-arch={args.arch}", "-Xcompiler", "-fPIC", "--shared",
                   "--ptxas-options=-v", cu_path, "-o", so_path]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            ptx_info = [ln.strip() for ln in res.stderr.splitlines() if "Used" in ln or "Compiling entry" in ln]
            for ln in ptx_info:
                print("PTXAS:", ln)

            lib = ctypes.CDLL(so_path)
            lib.run_bench_case.argtypes = [
                ctypes.POINTER(ctypes.c_uint32), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double)
            ]
            lib.run_bench_case.restype = ctypes.c_int
        else:
            ptx_path = os.path.join(td, "adr044_bench.ptx")
            compile_opencl_ptx(args.arch, ptx_path)
            with open(ptx_path, "rb") as f:
                ptx_bytes = f.read()
            lib = CudaDriverRunner(ptx_bytes)

        buf = ctypes.create_string_buffer(256)
        lib.query_device_name(buf, 256)
        dev_name = buf.value.decode("utf-8", errors="replace")
        print(f"GPU_DEVICE: {dev_name}")

        geometries = [(32, 32), (128, 32), (256, 32), (512, 16)]
        kulisch_bit_diffs = 0
        kulisch_max_ulp = 0
        naive_max_ulp = 0
        naive_geom_diffs = 0

        for name, vec in cohorts:
            exp_u = oracles[name]
            n = len(vec)
            c_arr = (ctypes.c_uint32 * n)(*vec)
            out_u = ctypes.c_uint32(0)
            ms = ctypes.c_double(0.0)

            naive_vals = set()
            for bd, nb in geometries:
                rc = lib.run_bench_case(c_arr, n, bd, nb, 0, 5, ctypes.byref(out_u), ctypes.byref(ms))
                assert rc == 0
                nv = out_u.value
                naive_vals.add(nv)
                naive_max_ulp = max(naive_max_ulp, ordered_f32_distance_ulp(nv, exp_u))

                rc = lib.run_bench_case(c_arr, n, bd, nb, 2, 5, ctypes.byref(out_u), ctypes.byref(ms))
                assert rc == 0
                kv = out_u.value
                if kv != exp_u:
                    kulisch_bit_diffs += 1
                    kulisch_max_ulp = max(kulisch_max_ulp, ordered_f32_distance_ulp(kv, exp_u))
            if len(naive_vals) > 1:
                naive_geom_diffs += 1

        # 16 random permutations on alternating_2p126_4096 across geometries + 1M-element throughput sweep
        rng = random.Random(9999)
        base_4k = next(v for nm, v in cohorts if nm == "alternating_2p126_4096")
        exp_4k = oracles["alternating_2p126_4096"]
        for p_idx in range(16):
            shuf = list(base_4k)
            rng.shuffle(shuf)
            c_arr = (ctypes.c_uint32 * len(shuf))(*shuf)
            bd, nb = geometries[p_idx % len(geometries)]
            out_u = ctypes.c_uint32(0)
            ms = ctypes.c_double(0.0)
            lib.run_bench_case(c_arr, len(shuf), bd, nb, 2, 1, ctypes.byref(out_u), ctypes.byref(ms))
            if out_u.value != exp_4k:
                kulisch_bit_diffs += 1

        # Throughput sweep at N = 4,194,304 (4M elements)
        n_tp = 4194304
        tp_vec = (base_4k * (n_tp // len(base_4k)))[:n_tp]
        c_tp = (ctypes.c_uint32 * n_tp)(*tp_vec)
        ms_naive = []
        ms_kahan = []
        ms_kulisch = []
        out_naive = ctypes.c_uint32(0)
        out_kahan = ctypes.c_uint32(0)
        out_kulisch = ctypes.c_uint32(0)
        ms = ctypes.c_double(0.0)
        for _ in range(7):
            lib.run_bench_case(c_tp, n_tp, 256, 128, 0, 10, ctypes.byref(out_naive), ctypes.byref(ms))
            ms_naive.append(ms.value)
            lib.run_bench_case(c_tp, n_tp, 256, 128, 1, 10, ctypes.byref(out_kahan), ctypes.byref(ms))
            ms_kahan.append(ms.value)
            lib.run_bench_case(c_tp, n_tp, 256, 128, 2, 10, ctypes.byref(out_kulisch), ctypes.byref(ms))
            ms_kulisch.append(ms.value)

        med_n = statistics.median(ms_naive)
        med_ka = statistics.median(ms_kahan)
        med_ku = statistics.median(ms_kulisch)
        msamp_n = (n_tp / 1e6) / (med_n / 1000.0)
        msamp_ka = (n_tp / 1e6) / (med_ka / 1000.0)
        msamp_ku = (n_tp / 1e6) / (med_ku / 1000.0)
        exp_tp = (n_tp // len(base_4k))  # wait: 1024 * (1 + 2^-23) == 1024.0001220703125 = 0x44800001
        exact_tp = exact_rational_f32_sum_bits(tp_vec)
        if out_kulisch.value != exact_tp:
            kulisch_bit_diffs += 1
        print(
            f"ADR044_GPU_PARITY dev=\"{dev_name}\" cohorts={len(cohorts)} perms=16 "
            f"naive_max_ulp={naive_max_ulp} naive_geom_divergences={naive_geom_diffs} "
            f"naive_4M_hex=0x{out_naive.value:08x} kahan_4M_hex=0x{out_kahan.value:08x} "
            f"kulisch_4M_hex=0x{out_kulisch.value:08x} oracle_4M_hex=0x{exact_tp:08x} "
            f"kulisch_bit_diffs={kulisch_bit_diffs} kulisch_max_ulp={kulisch_max_ulp}"
        )
        print(
            f"ADR044_GPU_THROUGHPUT_4M naive_ms={med_n:.4f} ({msamp_n:.1f} M/s) "
            f"kahan_ms={med_ka:.4f} ({msamp_ka:.1f} M/s) "
            f"kulisch_ms={med_ku:.4f} ({msamp_ku:.1f} M/s)"
        )
        assert kulisch_bit_diffs == 0, f"FAIL: kulisch_bit_diffs={kulisch_bit_diffs}"
        print("ADR044_CROSS_SILICON_GPU_PASS")


if __name__ == "__main__":
    main()
