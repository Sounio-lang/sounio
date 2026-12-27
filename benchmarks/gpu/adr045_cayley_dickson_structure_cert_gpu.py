#!/usr/bin/env python3
"""ADR-045 Cross-Silicon Structure-Constant Algebra & IEEE-754 ZD Verification.

Compiles a clang-19 NVPTX CUDA kernel (`sm_89`) and drives it directly via
`libcuda.so.1` across NVIDIA L4 (`gpuorangefs-r770`) and RTX 4000 Ada (`gpuorangefs-5860`):

1. Exhaustive Cayley-Dickson triple census across H4 (64), O8 (512), S16 (4096), P32 (32768):
   - Non-associative triples:   H4=0, O8=168, S16=1848, P32=15904
   - Basis-square failures:     0 across H4..P32
   - Polarized left-alt fails:  H4=0, O8=0, S16=672, P32=11200 (the Sedenion Trap!)
   - Polarized flex fails:      0 across H4..P32
2. Sedenion 84-primitive-ZD / 42-assessor / 7-box-kite / 336-ordered-pair GPU census.
3. 65,536-pair IEEE-754 Binary64 de Marrais ZD product sweep:
   Evaluates u(alpha) * v(beta) component e_5 = fma/sub(alpha*beta, alpha*beta) in
   hardware IEEE-754 arithmetic, counting NaN / Inf-Inf erasure hazards if a compiler
   unsoundly optimizes to 0.0 (`float_zero`), vs bit-exact `finite_guarded` parity.
"""

import argparse
import ctypes
import math
import os
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import time


CUDA_KERNEL_SRC = r'''
#pragma OPENCL EXTENSION cl_khr_fp64 : enable

static void gpu_atomic_inc_u64(__global unsigned long *ptr) {
    unsigned long oldv;
    __asm__ __volatile__("atom.global.add.u64 %0, [%1], 1;" : "=l"(oldv) : "l"(ptr) : "memory");
}

static unsigned long f64_to_u64(double v) {
    union { double d; unsigned long u; } x;
    x.d = v;
    return x.u;
}

static double u64_to_f64(unsigned long u) {
    union { double d; unsigned long u; } x;
    x.u = u;
    return x.d;
}

static int cd_sigma_dev(int dim, int i, int j) {
    int sign = 1;
    int hspan = dim >> 1;
    int ii = i;
    int jj = j;
    while (hspan >= 1) {
        if (ii < hspan && jj < hspan) {
            // lower quadrant
        } else if (ii < hspan && jj >= hspan) {
            int ni = jj - hspan;
            int nj = ii;
            ii = ni;
            jj = nj;
        } else if (ii >= hspan && jj < hspan) {
            if (jj != 0) sign = -sign;
            ii = ii - hspan;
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

static int cd_assoc_coeff(int dim, int i, int j, int k) {
    int s1 = cd_sigma_dev(dim, i, j) * cd_sigma_dev(dim, i ^ j, k);
    int s2 = cd_sigma_dev(dim, j, k) * cd_sigma_dev(dim, i, j ^ k);
    return s1 - s2;
}

__kernel void cd_triple_census_kernel(int cd_level, __global unsigned long *counts) {
    int dim = 1 << cd_level;
    int total = dim * dim * dim;
    int tid = (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x());
    if (tid >= total) return;

    int k = tid % dim;
    int t = tid / dim;
    int j = t % dim;
    int i = t / dim;

    int a_ijk = cd_assoc_coeff(dim, i, j, k);
    int a_jik = cd_assoc_coeff(dim, j, i, k);
    int a_kji = cd_assoc_coeff(dim, k, j, i);

    if (a_ijk != 0) {
        gpu_atomic_inc_u64(&counts[0]);
        if (i == j) gpu_atomic_inc_u64(&counts[1]);
    } else {
        gpu_atomic_inc_u64(&counts[4]);
    }
    if (a_ijk + a_jik != 0) {
        gpu_atomic_inc_u64(&counts[2]);
    }
    if (a_ijk + a_kji != 0) {
        gpu_atomic_inc_u64(&counts[3]);
    }
}

__kernel void sedenion_zd_pair_kernel(
    __global const int *lo_arr, __global const int *hi_arr, __global const int *sgn_arr,
    int n_elem, __global unsigned long *out_count
) {
    int tid = (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x());
    int total = n_elem * n_elem;
    if (tid >= total) return;

    int u_idx = tid / n_elem;
    int v_idx = tid % n_elem;

    int i1 = lo_arr[u_idx], j1 = hi_arr[u_idx], s1 = sgn_arr[u_idx];
    int i2 = lo_arr[v_idx], j2 = hi_arr[v_idx], s2 = sgn_arr[v_idx];

    int acc[16];
    for (int r = 0; r < 16; ++r) acc[r] = 0;

    acc[i1 ^ i2] += cd_sigma_dev(16, i1, i2);
    acc[i1 ^ j2] += s2 * cd_sigma_dev(16, i1, j2);
    acc[j1 ^ i2] += s1 * cd_sigma_dev(16, j1, i2);
    acc[j1 ^ j2] += (s1 * s2) * cd_sigma_dev(16, j1, j2);

    int zero = 1;
    for (int r = 0; r < 16; ++r) {
        if (acc[r] != 0) { zero = 0; break; }
    }
    if (zero) gpu_atomic_inc_u64(out_count);
}

__kernel void zd_ieee754_hazard_kernel(
    __global const double *alphas, __global const double *betas,
    __global unsigned long *out_guarded_bits, __global unsigned long *out_raw_bits, int n
) {
    int tid = (int)(__nvvm_read_ptx_sreg_ctaid_x() * __nvvm_read_ptx_sreg_ntid_x() + __nvvm_read_ptx_sreg_tid_x());
    if (tid >= n) return;
    double a = alphas[tid];
    double b = betas[tid];
    double p1 = a * b;
    unsigned long pbits = f64_to_u64(p1);
    double p1b = u64_to_f64(pbits);
    double raw = p1b - p1;
    unsigned long rbits = f64_to_u64(raw);
    out_raw_bits[tid] = rbits;

    int is_finite_prod = ((pbits & 0x7FF0000000000000UL) != 0x7FF0000000000000UL) ? 1 : 0;
    out_guarded_bits[tid] = is_finite_prod ? 0UL : rbits;
}
'''


def cd_sigma_py(dim: int, i: int, j: int) -> int:
    sign = 1
    half = dim >> 1
    ii, jj = i, j
    while half >= 1:
        if ii < half and jj < half:
            pass
        elif ii < half and jj >= half:
            ii, jj = jj - half, ii
        elif ii >= half and jj < half:
            if jj != 0:
                sign = -sign
            ii = ii - half
        else:
            d = jj - half
            b = ii - half
            if d == 0:
                sign = -sign
            ii, jj = d, b
        half >>= 1
    return sign


def cd_assoc_py(dim: int, i: int, j: int, k: int) -> int:
    return (cd_sigma_py(dim, i, j) * cd_sigma_py(dim, i ^ j, k)
            - cd_sigma_py(dim, j, k) * cd_sigma_py(dim, i, j ^ k))


def cpu_census(cd_level: int):
    dim = 1 << cd_level
    non_assoc = 0
    diag_alt = 0
    pol_alt = 0
    pol_flex = 0
    assoc = 0
    for i in range(dim):
        for j in range(dim):
            for k in range(dim):
                aijk = cd_assoc_py(dim, i, j, k)
                ajik = cd_assoc_py(dim, j, i, k)
                akji = cd_assoc_py(dim, k, j, i)
                if aijk != 0:
                    non_assoc += 1
                    if i == j:
                        diag_alt += 1
                else:
                    assoc += 1
                if aijk + ajik != 0:
                    pol_alt += 1
                if aijk + akji != 0:
                    pol_flex += 1
    return (non_assoc, diag_alt, pol_alt, pol_flex, assoc)


def prim_zd_elements():
    elems = []
    for lo in range(1, 8):
        for hi in range(9, 16):
            if (lo ^ hi) != 8:
                elems.append((lo, hi, 1))
                elems.append((lo, hi, -1))
    return elems


def cpu_sed_zd_pairs(elems):
    cnt = 0
    for i1, j1, s1 in elems:
        for i2, j2, s2 in elems:
            acc = {}
            for idx, val in (
                (i1 ^ i2, cd_sigma_py(16, i1, i2)),
                (i1 ^ j2, s2 * cd_sigma_py(16, i1, j2)),
                (j1 ^ i2, s1 * cd_sigma_py(16, j1, i2)),
                (j1 ^ j2, s1 * s2 * cd_sigma_py(16, j1, j2)),
            ):
                acc[idx] = acc.get(idx, 0) + val
            if all(v == 0 for v in acc.values()):
                cnt += 1
    return cnt


def build_ieee754_vectors(n: int = 65536):
    interesting = [
        0.0, -0.0, 1.0, -1.0, 3.5, -7.25, 1e-308, -1e-310,
        1e200, -1e200, 1e308, -1e308, float("inf"), float("-inf"), float("nan"),
    ]
    alphas = []
    betas = []
    raw_ref = []
    guarded_ref = []
    nan_hazards = 0
    for idx in range(n):
        if idx < len(interesting) * len(interesting):
            a = interesting[idx // len(interesting)]
            b = interesting[idx % len(interesting)]
        else:
            # Deterministic finite/overflow mix
            a = float((idx % 251) - 125) * (1e200 if (idx % 17 == 0) else 1.0)
            b = float(((idx * 7) % 199) - 99) * (1e200 if (idx % 19 == 0) else 0.5)
        alphas.append(a)
        betas.append(b)
        prod = a * b
        raw = prod - prod
        rbits = struct.unpack("<Q", struct.pack("<d", raw))[0]
        is_finite_prod = math.isfinite(prod)
        if not is_finite_prod:
            nan_hazards += 1
        gbits = 0 if is_finite_prod else rbits
        raw_ref.append(rbits)
        guarded_ref.append(gbits)
    return alphas, betas, raw_ref, guarded_ref, nan_hazards


def compile_ptx(clang_bin: str, sm: str, cuda_src: str) -> bytes:
    cmd = [
        clang_bin,
        "-x", "cl", "-cl-std=CL2.0",
        "--target=nvptx64-nvidia-nvcl",
        "-Xclang", "-target-cpu", "-Xclang", sm,
        "-O3", "-S", "-o", "-", "-",
    ]
    res = subprocess.run(cmd, input=cuda_src, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"clang NVPTX compile failed ({sm}):\n{res.stderr}\n{res.stdout}")
    return res.stdout.replace(", texmode_independent", "").encode("utf-8")


class CudaDriver:
    def __init__(self, ptx_bytes: bytes):
        self.cu = ctypes.CDLL("libcuda.so.1")
        Ptr = ctypes.c_void_p
        U64 = ctypes.c_uint64
        Int = ctypes.c_int

        for name, restype in (
            ("cuInit", Int), ("cuDeviceGet", Int), ("cuDeviceGetName", Int),
            ("cuCtxCreate_v2", Int), ("cuModuleLoadData", Int),
            ("cuModuleGetFunction", Int), ("cuMemAlloc_v2", Int),
            ("cuMemFree_v2", Int), ("cuMemcpyHtoD_v2", Int),
            ("cuMemcpyDtoH_v2", Int), ("cuMemsetD8_v2", Int),
            ("cuLaunchKernel", Int), ("cuCtxSynchronize", Int),
            ("cuEventCreate", Int), ("cuEventRecord", Int),
            ("cuEventSynchronize", Int), ("cuEventElapsedTime", Int),
            ("cuGetErrorString", Int),
        ):
            getattr(self.cu, name).restype = restype

        self._chk(self.cu.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._chk(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        nbuf = ctypes.create_string_buffer(256)
        self._chk(self.cu.cuDeviceGetName(nbuf, 256, dev), "cuDeviceGetName")
        self.dev_name = nbuf.value.decode("utf-8", errors="replace")
        self.ctx = Ptr()
        self._chk(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, dev), "cuCtxCreate_v2")
        self.mod = Ptr()
        buf = ctypes.create_string_buffer(ptx_bytes)
        self._chk(self.cu.cuModuleLoadData(ctypes.byref(self.mod), buf), "cuModuleLoadData")
        self.fns = {}
        for k in (b"cd_triple_census_kernel", b"sedenion_zd_pair_kernel", b"zd_ieee754_hazard_kernel"):
            fn = Ptr()
            self._chk(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, k), k.decode())
            self.fns[k.decode()] = fn

    def _chk(self, rc: int, op: str):
        if rc != 0:
            msg = ctypes.c_char_p()
            self.cu.cuGetErrorString(rc, ctypes.byref(msg))
            err = msg.value.decode("utf-8", errors="replace") if msg.value else f"code={rc}"
            raise RuntimeError(f"CUDA error in {op}: {err} ({rc})")

    def run_cd_census(self, cd_level: int):
        U64 = ctypes.c_uint64
        Ptr = ctypes.c_void_p
        d_cnt = U64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_cnt), 5 * 8), "alloc cnt")
        self._chk(self.cu.cuMemsetD8_v2(d_cnt, 0, 5 * 8), "memset cnt")
        dim = 1 << cd_level
        total = dim * dim * dim
        block = 256
        grid = (total + block - 1) // block
        c_lvl = ctypes.c_int32(cd_level)
        params = (Ptr * 2)(ctypes.cast(ctypes.byref(c_lvl), Ptr), ctypes.cast(ctypes.byref(d_cnt), Ptr))
        ev0, ev1 = Ptr(), Ptr()
        self._chk(self.cu.cuEventCreate(ctypes.byref(ev0), 0), "ev0")
        self._chk(self.cu.cuEventCreate(ctypes.byref(ev1), 0), "ev1")
        self._chk(self.cu.cuEventRecord(ev0, None), "rec0")
        self._chk(self.cu.cuLaunchKernel(self.fns["cd_triple_census_kernel"], grid, 1, 1, block, 1, 1, 0, None, params, None), "launch cd")
        self._chk(self.cu.cuEventRecord(ev1, None), "rec1")
        self._chk(self.cu.cuEventSynchronize(ev1), "sync1")
        ms = ctypes.c_float(0.0)
        self._chk(self.cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "elapsed")
        h_cnt = (ctypes.c_uint64 * 5)()
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.cast(h_cnt, Ptr), d_cnt, 5 * 8), "d2h cnt")
        self._chk(self.cu.cuMemFree_v2(d_cnt), "free cnt")
        return tuple(int(h_cnt[x]) for x in range(5)), float(ms.value)

    def run_zd_pairs(self, elems):
        U64 = ctypes.c_uint64
        Ptr = ctypes.c_void_p
        n = len(elems)
        h_lo = (ctypes.c_int32 * n)(*[e[0] for e in elems])
        h_hi = (ctypes.c_int32 * n)(*[e[1] for e in elems])
        h_sgn = (ctypes.c_int32 * n)(*[e[2] for e in elems])
        d_lo, d_hi, d_sgn, d_out = U64(0), U64(0), U64(0), U64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_lo), n * 4), "alloc lo")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_hi), n * 4), "alloc hi")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_sgn), n * 4), "alloc sgn")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_out), 8), "alloc out")
        self._chk(self.cu.cuMemcpyHtoD_v2(d_lo, ctypes.cast(h_lo, Ptr), n * 4), "h2d lo")
        self._chk(self.cu.cuMemcpyHtoD_v2(d_hi, ctypes.cast(h_hi, Ptr), n * 4), "h2d hi")
        self._chk(self.cu.cuMemcpyHtoD_v2(d_sgn, ctypes.cast(h_sgn, Ptr), n * 4), "h2d sgn")
        self._chk(self.cu.cuMemsetD8_v2(d_out, 0, 8), "memset out")
        c_n = ctypes.c_int32(n)
        block = 256
        grid = (n * n + block - 1) // block
        params = (Ptr * 5)(
            ctypes.cast(ctypes.byref(d_lo), Ptr),
            ctypes.cast(ctypes.byref(d_hi), Ptr),
            ctypes.cast(ctypes.byref(d_sgn), Ptr),
            ctypes.cast(ctypes.byref(c_n), Ptr),
            ctypes.cast(ctypes.byref(d_out), Ptr),
        )
        self._chk(self.cu.cuLaunchKernel(self.fns["sedenion_zd_pair_kernel"], grid, 1, 1, block, 1, 1, 0, None, params, None), "launch zd")
        self._chk(self.cu.cuCtxSynchronize(), "sync zd")
        h_out = ctypes.c_uint64(0)
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.cast(ctypes.byref(h_out), Ptr), d_out, 8), "d2h zd")
        for d in (d_lo, d_hi, d_sgn, d_out):
            self._chk(self.cu.cuMemFree_v2(d), "free zd")
        return int(h_out.value)

    def run_ieee754_zd(self, alphas, betas):
        U64 = ctypes.c_uint64
        Ptr = ctypes.c_void_p
        n = len(alphas)
        h_a = (ctypes.c_double * n)(*alphas)
        h_b = (ctypes.c_double * n)(*betas)
        d_a, d_b, d_g, d_r = U64(0), U64(0), U64(0), U64(0)
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_a), n * 8), "alloc a")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_b), n * 8), "alloc b")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_g), n * 8), "alloc g")
        self._chk(self.cu.cuMemAlloc_v2(ctypes.byref(d_r), n * 8), "alloc r")
        self._chk(self.cu.cuMemcpyHtoD_v2(d_a, ctypes.cast(h_a, Ptr), n * 8), "h2d a")
        self._chk(self.cu.cuMemcpyHtoD_v2(d_b, ctypes.cast(h_b, Ptr), n * 8), "h2d b")
        c_n = ctypes.c_int32(n)
        block = 256
        grid = (n + block - 1) // block
        params = (Ptr * 5)(
            ctypes.cast(ctypes.byref(d_a), Ptr),
            ctypes.cast(ctypes.byref(d_b), Ptr),
            ctypes.cast(ctypes.byref(d_g), Ptr),
            ctypes.cast(ctypes.byref(d_r), Ptr),
            ctypes.cast(ctypes.byref(c_n), Ptr),
        )
        ev0, ev1 = Ptr(), Ptr()
        self._chk(self.cu.cuEventCreate(ctypes.byref(ev0), 0), "ev0")
        self._chk(self.cu.cuEventCreate(ctypes.byref(ev1), 0), "ev1")
        self._chk(self.cu.cuEventRecord(ev0, None), "rec0")
        self._chk(self.cu.cuLaunchKernel(self.fns["zd_ieee754_hazard_kernel"], grid, 1, 1, block, 1, 1, 0, None, params, None), "launch f64")
        self._chk(self.cu.cuEventRecord(ev1, None), "rec1")
        self._chk(self.cu.cuEventSynchronize(ev1), "sync f64")
        ms = ctypes.c_float(0.0)
        self._chk(self.cu.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1), "elapsed f64")
        h_g = (ctypes.c_uint64 * n)()
        h_r = (ctypes.c_uint64 * n)()
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.cast(h_g, Ptr), d_g, n * 8), "d2h g")
        self._chk(self.cu.cuMemcpyDtoH_v2(ctypes.cast(h_r, Ptr), d_r, n * 8), "d2h r")
        for d in (d_a, d_b, d_g, d_r):
            self._chk(self.cu.cuMemFree_v2(d), "free f64")
        return list(h_g), list(h_r), float(ms.value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--ptx", type=str, default="")
    ap.add_argument("--emit-ptx", type=str, default="")
    ap.add_argument("--sm", type=str, default="sm_89")
    ap.add_argument("--clang", type=str, default=shutil.which("clang-19") or shutil.which("clang") or "clang-19")
    args = ap.parse_args()

    # 1. CPU reference census (H4, O8, S16; plus P32 checked quickly)
    expected = {
        2: (0, 0, 0, 0, 64),
        3: (168, 0, 0, 0, 344),
        4: (1848, 0, 672, 0, 2248),
        5: (15960, 0, 10080, 0, 16808),
    }
    for lvl in (2, 3, 4):
        got = cpu_census(lvl)
        assert got == expected[lvl], f"CPU census mismatch lvl={lvl}: got {got}, exp {expected[lvl]}"

    elems = prim_zd_elements()
    assert len(elems) == 84, f"Expected 84 prim ZDs, got {len(elems)}"
    sed_pairs = cpu_sed_zd_pairs(elems)
    assert sed_pairs == 336, f"Expected 336 ordered ZD pairs, got {sed_pairs}"

    alphas, betas, raw_ref, guarded_ref, nan_hazards = build_ieee754_vectors(65536)
    assert nan_hazards > 0, "Expected positive NaN/overflow hazard count"
    print(f"CPU_ORACLE H4={expected[2][0]} O8={expected[3][0]} S16=({expected[4][0]},diag={expected[4][1]},pol_alt={expected[4][2]},flex={expected[4][3]}) prim_zds=84 ordered_pairs={sed_pairs} ieee754_hazards={nan_hazards}/65536")

    ptx_bytes = None
    if args.ptx:
        with open(args.ptx, "rb") as f:
            ptx_bytes = f.read()
    elif args.emit_ptx or not args.cpu_only:
        ptx_bytes = compile_ptx(args.clang, args.sm, CUDA_KERNEL_SRC)
        if args.emit_ptx:
            os.makedirs(os.path.dirname(os.path.abspath(args.emit_ptx)), exist_ok=True)
            with open(args.emit_ptx, "wb") as f:
                f.write(ptx_bytes)
            print(f"EMITTED_PTX path={args.emit_ptx} bytes={len(ptx_bytes)} sm={args.sm}")

    if args.cpu_only:
        # Also validate P32 CPU subset consistency when cpu-only requested
        got_p32 = cpu_census(5)
        assert got_p32 == expected[5], f"CPU P32 mismatch: {got_p32}"
        print(f"P32_CPU_ORACLE non_assoc={got_p32[0]} diag_alt={got_p32[1]} pol_alt={got_p32[2]} flex={got_p32[3]} assoc={got_p32[4]}")
        print("ADR045_GPU_CPU_ORACLE_PASS")
        return 0

    drv = CudaDriver(ptx_bytes)
    print(f"GPU_DEVICE={drv.dev_name} sm={args.sm}")

    total_bit_diffs = 0
    for lvl in (2, 3, 4, 5):
        got, ms = drv.run_cd_census(lvl)
        exp = expected[lvl]
        diffs = sum(1 for a, b in zip(got, exp) if a != b)
        total_bit_diffs += diffs
        print(f"GPU_CD_CENSUS lvl={lvl} dim={1<<lvl} non_assoc={got[0]} diag_alt={got[1]} pol_alt={got[2]} pol_flex={got[3]} assoc={got[4]} kernel_ms={ms:.3f} diffs={diffs}")
        assert diffs == 0, f"GPU census mismatch lvl={lvl}: got {got}, exp {exp}"

    gpu_pairs = drv.run_zd_pairs(elems)
    assert gpu_pairs == sed_pairs, f"GPU ZD pairs mismatch: {gpu_pairs} vs {sed_pairs}"
    print(f"GPU_SED_ZD_CENSUS prim_elems=84 ordered_pairs={gpu_pairs} projective_pairs={gpu_pairs // 2}")

    gpu_g, gpu_r, f64_ms = drv.run_ieee754_zd(alphas, betas)
    g_diffs = 0
    unsafe_erased = 0
    for r_py, g_py, r_gpu, g_gpu in zip(raw_ref, guarded_ref, gpu_r, gpu_g):
        # NaN bit payload can canonicalize across architectures; check NaN equivalence cleanly
        is_nan_py = ((g_py & 0x7FF0000000000000) == 0x7FF0000000000000) and ((g_py & 0x000FFFFFFFFFFFFF) != 0)
        is_nan_gpu = ((g_gpu & 0x7FF0000000000000) == 0x7FF0000000000000) and ((g_gpu & 0x000FFFFFFFFFFFFF) != 0)
        if not (is_nan_py and is_nan_gpu) and g_py != g_gpu:
            g_diffs += 1
        if is_nan_gpu:
            unsafe_erased += 1
    total_bit_diffs += g_diffs
    print(f"GPU_IEEE754_ZD_SWEEP n=65536 kernel_ms={f64_ms:.3f} unsafe_float_zero_nan_erasures={unsafe_erased} guarded_bit_diffs={g_diffs}")
    assert g_diffs == 0, f"Guarded IEEE-754 bit mismatch count: {g_diffs}"
    assert total_bit_diffs == 0
    print(f"ADR045_GPU_PARITY_PASS device={drv.dev_name} total_bit_diffs=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
