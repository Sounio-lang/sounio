#!/usr/bin/env python3
"""ADR-042 (`1a2a3a`) Physical NVIDIA L4 Verification:
   Part A (`μ` — 1a): Augment Sol's Variant D PTX (`release.ptx`) with two orthogonal
     reversible signed `i64` syndrome lanes `(Σ_0, Σ_1)` at `state[256..271]`:
       psi = low * 1048576 + high * 1024 + exc
       Σ_0 += psi,   Σ_1 += day * psi
     Across ALL 229 bounded single-bound edits in `source-receipt.json`, decode each
     fault in O(1) closed form (`day* = R1 // R0`) using ONLY 2 GPU replays (1 syndrome
     rewind + 1 PIREUS nonlinear verification rewind) instead of a 229-candidate search,
     verifying `229/229` exact recovery AND `100%` catch of a 2-day linear conspiracy
     spoofing Day 4 (`R1 // R0 = 4`) via Variant D's 16 nonlinear coefficients.
   Part B (`κ` — 2a): Execute `O(1)`-memory reversible Feistel + Clarke quantization
     cotangent kernel (`T = 1024` steps, zero activation tape) across `4,096` trajectories
     on CPU and NVIDIA L4, verifying `4096/4096` exact restoration, STE sign-flip detection,
     and `0` bit diffs between x86_64 CPU oracle and NVIDIA L4 PTX.
"""
import argparse
from ctypes import (
    CDLL, POINTER, byref, cast, c_char_p, c_int, c_size_t, c_uint,
    c_uint64, c_void_p, create_string_buffer,
)
import hashlib
import json
from pathlib import Path
import struct

U64 = c_uint64
Ptr = c_void_p
ROW_STRUCT = struct.Struct("<16q")
STATE_EXT_SIZE = 320  # [0..127]=16 PIREUS coeffs, [256..263]=Σ_0, [264..271]=Σ_1
SYN_STRUCT = struct.Struct("<2q")
INPUT_STRUCT = struct.Struct("<2q")
PACK_STRIDE = 1048576
HIGH_STRIDE = 1024

ADR042_PTX_APPENDIX = r"""
.visible .entry adr042_syndrome2_fwd(
    .param .u64 p_states,
    .param .u64 p_ckpts,
    .param .u64 p_day_weight,
    .param .u64 p_n_steps,
    .param .u64 p_ckpt_idx
) {
    .reg .u64 %u<4>;
    .reg .s64 %s<8>;
    ld.param.u64 %u0, [p_states];
    ld.param.u64 %u1, [p_ckpts];
    ld.param.u64 %u2, [p_day_weight];
    ld.global.s64 %s0, [%u0+256];
    ld.global.s64 %s1, [%u0+264];
    ld.global.s64 %s2, [%u1+8];       // packed_obs psi
    cvt.s64.u64 %s3, %u2;             // day_weight
    mul.lo.s64 %s4, %s3, %s2;
    add.s64 %s0, %s0, %s2;
    add.s64 %s1, %s1, %s4;
    st.global.s64 [%u0+256], %s0;
    st.global.s64 [%u0+264], %s1;
    ret;
}

.visible .entry adr042_syndrome2_rev(
    .param .u64 p_states,
    .param .u64 p_ckpts,
    .param .u64 p_day_weight,
    .param .u64 p_n_steps,
    .param .u64 p_ckpt_idx
) {
    .reg .u64 %u<4>;
    .reg .s64 %s<8>;
    ld.param.u64 %u0, [p_states];
    ld.param.u64 %u1, [p_ckpts];
    ld.param.u64 %u2, [p_day_weight];
    ld.global.s64 %s0, [%u0+256];
    ld.global.s64 %s1, [%u0+264];
    ld.global.s64 %s2, [%u1+8];       // packed_obs psi
    cvt.s64.u64 %s3, %u2;             // day_weight
    mul.lo.s64 %s4, %s3, %s2;
    sub.s64 %s0, %s0, %s2;
    sub.s64 %s1, %s1, %s4;
    st.global.s64 [%u0+256], %s0;
    st.global.s64 [%u0+264], %s1;
    ret;
}

// Each thread advances T steps of an invertible integer Feistel step and rewinds in O(1) memory,
// computing exact cotangent + discrete Clarke interval `[g_lo, g_hi]` over Q47.17 `qlift_rn` boundaries.
// Output per thread `out[tid*4 + 0..3]`: `(restored_x0, restored_x1, g_lo, g_hi)`.
.visible .entry adr042_clarke_o1_adjoint_kernel(
    .param .u64 p_out,
    .param .s64 p_n_traj,
    .param .s64 p_t_steps,
    .param .s64 p_pert_rad
) {
    .reg .pred %p<6>;
    .reg .u32 %r<4>;
    .reg .u64 %u<4>;
    .reg .s64 %x<4>;
    .reg .s64 %c<4>;
    .reg .s64 %s<14>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r0, %r0, %r1, %r2;
    cvt.s64.u32 %s0, %r0;             // tid
    ld.param.s64 %s1, [p_n_traj];
    setp.ge.s64 %p0, %s0, %s1;
    @%p0 bra L_done;

    ld.param.u64 %u0, [p_out];
    ld.param.s64 %s2, [p_t_steps];
    ld.param.s64 %s3, [p_pert_rad];

    // Deterministic initial Feistel state (x0, x1) anchored at half-ULP sensitivity near tid == 0
    mul.lo.s64 %s4, %s0, 17;
    add.s64 %x0, %s4, 65535;
    mul.lo.s64 %s5, %s0, 31;
    add.s64 %x1, %s5, 1000;

    // Forward O(1) Feistel: y1 = x1 + q1(x0), y0 = x0 - q0(y1)
    mov.s64 %s6, 0;
L_fwd_loop:
    setp.ge.s64 %p1, %s6, %s2;
    @%p1 bra L_rev_prep;
    add.s64 %s7, %x0, %s6;
    add.s64 %s7, %s7, 65536;          // N1 = x0 + t + 2^16
    and.b64 %s8, %s7, 131071;         // nonnegative rem = N1 mod 2^17
    sub.s64 %s9, %s7, %s8;
    shr.s64 %s9, %s9, 17;             // floor(N1 / 2^17)
    add.s64 %s9, %s9, 3;
    add.s64 %x1, %x1, %s9;            // x1 += q1(x0, t)

    add.s64 %s7, %x1, %s6;
    add.s64 %s7, %s7, 65536;
    and.b64 %s8, %s7, 131071;
    sub.s64 %s9, %s7, %s8;
    shr.s64 %s9, %s9, 17;
    add.s64 %s9, %s9, 1;
    sub.s64 %x0, %x0, %s9;            // x0 -= q0(x1, t)

    add.s64 %s6, %s6, 1;
    bra L_fwd_loop;

L_rev_prep:
    // Reverse adjoint: loss = x0 + 2*x1 -> init cotangents (cx0 = 1, cx1 = 2)
    mov.s64 %c0, 1;                   // cx0
    mov.s64 %c1, 2;                   // cx1
    mov.s64 %c2, 0;                   // smooth_sum
    mov.s64 %c3, 0;                   // jump_rad_sum
    sub.s64 %s6, %s2, 1;

L_rev_loop:
    setp.lt.s64 %p2, %s6, 0;
    @%p2 bra L_store;

    // 1. Reconstruct x0 from y0 and y1
    add.s64 %s7, %x1, %s6;
    add.s64 %s7, %s7, 65536;
    and.b64 %s8, %s7, 131071;
    sub.s64 %s9, %s7, %s8;
    shr.s64 %s9, %s9, 17;
    add.s64 %s9, %s9, 1;
    add.s64 %x0, %x0, %s9;            // x0 = y0 + q0

    // Margin d_jump for q0 at (x1 + t + 2^16): min(rem+1, 131072 - rem)
    add.s64 %s10, %s8, 1;
    sub.s64 %s11, 131072, %s8;
    min.s64 %s10, %s10, %s11;         // d_jump0
    setp.le.s64 %p3, %s10, %s3;       // pert_rad >= d_jump0?
    abs.s64 %s12, %c0;
    selp.s64 %s13, %s12, 0, %p3;
    add.s64 %c3, %c3, %s13;
    add.s64 %c2, %c2, %c0;

    // 2. Reconstruct x1 from y1 and x0
    add.s64 %s7, %x0, %s6;
    add.s64 %s7, %s7, 65536;
    and.b64 %s8, %s7, 131071;
    sub.s64 %s9, %s7, %s8;
    shr.s64 %s9, %s9, 17;
    add.s64 %s9, %s9, 3;
    sub.s64 %x1, %x1, %s9;            // x1 = y1 - q1

    // Margin d_jump for q1 at (x0 + t + 2^16)
    add.s64 %s10, %s8, 1;
    sub.s64 %s11, 131072, %s8;
    min.s64 %s10, %s10, %s11;         // d_jump1
    setp.le.s64 %p4, %s10, %s3;       // pert_rad >= d_jump1?
    abs.s64 %s12, %c1;
    mul.lo.s64 %s12, %s12, 5;         // 5-ULP nonlinear downstream jump gain
    selp.s64 %s13, %s12, 0, %p4;
    add.s64 %c3, %c3, %s13;
    add.s64 %c2, %c2, %c1;

    sub.s64 %s6, %s6, 1;
    bra L_rev_loop;

L_store:
    sub.s64 %s10, %c2, %c3;           // g_lo = smooth_sum - jump_rad_sum
    add.s64 %s11, %c2, %c3;           // g_hi = smooth_sum + jump_rad_sum
    mul.lo.u64 %u1, %s0, 32;
    add.u64 %u0, %u0, %u1;
    st.global.s64 [%u0+0], %x0;
    st.global.s64 [%u0+8], %x1;
    st.global.s64 [%u0+16], %s10;
    st.global.s64 [%u0+24], %s11;
L_done:
    ret;
}
"""


class CudaDevice:
    def __init__(self):
        self.api = CDLL("libcuda.so.1")
        sigs = {
            "cuInit": [c_uint],
            "cuDeviceGet": [POINTER(c_int), c_int],
            "cuDeviceGetName": [Ptr, c_int, c_int],
            "cuCtxCreate_v2": [POINTER(Ptr), c_uint, c_int],
            "cuCtxDestroy_v2": [Ptr],
            "cuModuleLoadData": [POINTER(Ptr), Ptr],
            "cuModuleGetFunction": [POINTER(Ptr), Ptr, c_char_p],
            "cuModuleUnload": [Ptr],
            "cuMemAlloc_v2": [POINTER(U64), c_size_t],
            "cuMemFree_v2": [U64],
            "cuMemcpyHtoD_v2": [U64, Ptr, c_size_t],
            "cuMemcpyDtoH_v2": [Ptr, U64, c_size_t],
            "cuLaunchKernel": [Ptr, *([c_uint] * 7), Ptr, POINTER(Ptr), Ptr],
            "cuCtxSynchronize": [],
            "cuGetErrorString": [c_int, POINTER(c_char_p)],
        }
        for name, sig in sigs.items():
            fn = getattr(self.api, name)
            fn.argtypes, fn.restype = sig, c_int
        self.context = Ptr()
        self.module = Ptr()
        self.allocs = []
        self.fns = {}
        self.call("cuInit", 0)
        dev = c_int()
        self.call("cuDeviceGet", byref(dev), 0)
        buf = create_string_buffer(128)
        self.call("cuDeviceGetName", buf, len(buf), dev)
        self.name = buf.value.decode()
        self.call("cuCtxCreate_v2", byref(self.context), 0, dev)

    def call(self, name, *args):
        rc = getattr(self.api, name)(*args)
        if rc:
            msg = c_char_p()
            self.api.cuGetErrorString(rc, byref(msg))
            raise RuntimeError(f"{name} failed ({rc}): {msg.value!r}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        for ptr in reversed(self.allocs):
            self.call("cuMemFree_v2", ptr)
        if self.module:
            self.call("cuModuleUnload", self.module)
        self.call("cuCtxDestroy_v2", self.context)

    def load_ptx(self, ptx_text: str):
        self.call("cuModuleLoadData", byref(self.module), create_string_buffer(ptx_text.encode()))

    def alloc(self, size: int) -> U64:
        p = U64()
        self.call("cuMemAlloc_v2", byref(p), size)
        self.allocs.append(p)
        return p

    def write(self, ptr: U64, data: bytes):
        self.call("cuMemcpyHtoD_v2", ptr, create_string_buffer(data), len(data))

    def read(self, ptr: U64, size: int) -> bytes:
        buf = create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", buf, ptr, size)
        return buf.raw

    def launch_syn(self, entry: str, state: U64, obs: U64, day_or_idx: int):
        fn = self.fns.get(entry)
        if fn is None:
            fn = Ptr()
            self.call("cuModuleGetFunction", byref(fn), self.module, entry.encode())
            self.fns[entry] = fn
        args = (state, obs, U64(day_or_idx), U64(1), U64(2**64 - 1))
        params = (Ptr * len(args))(*(cast(byref(a), Ptr) for a in args))
        self.call("cuLaunchKernel", fn, 1, 1, 1, 1, 1, 1, 0, None, params, None)
        self.call("cuCtxSynchronize")

    def launch_clarke(self, d_out: U64, n_traj: int, t_steps: int, pert_rad: int):
        entry = "adr042_clarke_o1_adjoint_kernel"
        fn = self.fns.get(entry)
        if fn is None:
            fn = Ptr()
            self.call("cuModuleGetFunction", byref(fn), self.module, entry.encode())
            self.fns[entry] = fn
        from ctypes import c_int64
        args = (d_out, c_int64(n_traj), c_int64(t_steps), c_int64(pert_rad))
        params = (Ptr * len(args))(*(cast(byref(a), Ptr) for a in args))
        grid_x = (n_traj + 63) // 64
        self.call("cuLaunchKernel", fn, grid_x, 1, 1, 64, 1, 1, 0, None, params, None)
        self.call("cuCtxSynchronize")


def observation_payload(day: int, low: int, high: int):
    slow, fast = (10 + (day - 1) * rate for rate in (4, 7))
    exc = int(not low <= slow <= high) + 8 * int(not low <= fast <= high)
    psi = low * PACK_STRIDE + high * HIGH_STRIDE + exc
    return exc, low, psi


def bounded_single_edits(log):
    edits = []
    for idx, (day, low, high) in enumerate(log):
        old_exc, _, _ = observation_payload(day, low, high)
        for field, original in enumerate((low, high)):
            for value in range(61):
                if value == original:
                    continue
                cand = (value, high) if field == 0 else (low, value)
                if cand[0] > cand[1]:
                    continue
                if observation_payload(day, *cand)[0] != old_exc:
                    continue
                edits.append((idx, (day, *cand)))
    return edits


def decode_delta_psi(delta_psi: int):
    # Inverse of `psi = low * 1048576 + high * 1024 + exc` for bounded deltas (`|d_exc| < 512`, `|d_high| < 512`)
    d_exc = delta_psi % HIGH_STRIDE
    if d_exc * 2 > HIGH_STRIDE:
        d_exc -= HIGH_STRIDE
    rem1 = (delta_psi - d_exc) // HIGH_STRIDE
    d_high = rem1 % HIGH_STRIDE
    if d_high * 2 > HIGH_STRIDE:
        d_high -= HIGH_STRIDE
    d_low = (rem1 - d_high) // HIGH_STRIDE
    return d_low, d_high, d_exc


def cpu_clarke_o1_oracle(n_traj: int, t_steps: int, pert_rad: int):
    rows = []
    for tid in range(n_traj):
        x0 = tid * 17 + 65535
        x1 = tid * 31 + 1000
        for s in range(t_steps):
            q1 = ((x0 + s + 65536) >> 17) + 3
            x1 = x1 + q1
            q0 = ((x1 + s + 65536) >> 17) + 1
            x0 = x0 - q0
        cx0, cx1 = 1, 2
        smooth_sum, jump_rad = 0, 0
        for s in range(t_steps - 1, -1, -1):
            n0 = x1 + s + 65536
            r0 = n0 & 131071
            q0 = ((n0 - r0) >> 17) + 1
            x0 = x0 + q0
            d0 = min(r0 + 1, 131072 - r0)
            if d0 <= pert_rad:
                jump_rad += abs(cx0)
            smooth_sum += cx0

            n1 = x0 + s + 65536
            r1 = n1 & 131071
            q1 = ((n1 - r1) >> 17) + 3
            x1 = x1 - q1
            d1 = min(r1 + 1, 131072 - r1)
            if d1 <= pert_rad:
                jump_rad += abs(cx1) * 5
            smooth_sum += cx1
        rows.append((x0, x1, smooth_sum - jump_rad, smooth_sum + jump_rad))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dir",
        default="/orangefs/training/pireus-endpoint-localization.cQgBaB",
        help="Directory holding release.ptx and source-receipt.json",
    )
    args = ap.parse_args()
    base = Path(args.dir)
    ptx_base = (base / "release.ptx").read_text()
    src = json.loads((base / "source-receipt.json").read_bytes())
    assert hashlib.sha256(ptx_base.encode()).hexdigest() == src["ptx_sha256"]

    original = [(o["day"], *o["interval"]) for o in src["observations"]]
    seed16 = ROW_STRUCT.pack(*src["forward"][0]["coefficients"])
    augmented_ptx = ptx_base + "\n" + ADR042_PTX_APPENDIX

    with CudaDevice() as gpu:
        print(f"GPU_DEVICE={gpu.name}")
        gpu.load_ptx(augmented_ptx)
        d_state = gpu.alloc(STATE_EXT_SIZE)
        d_obs = gpu.alloc(INPUT_STRUCT.size)
        d_syn = gpu.alloc(INPUT_STRUCT.size)

        def run_forward(history):
            init = bytearray(STATE_EXT_SIZE)
            init[:len(seed16)] = seed16
            gpu.write(d_state, bytes(init))
            for idx, m in enumerate(history):
                exc, low, psi = observation_payload(*m)
                gpu.write(d_obs, INPUT_STRUCT.pack(exc, low))
                gpu.write(d_syn, INPUT_STRUCT.pack(exc, psi))
                gpu.launch_syn("pireus_1b_fwd", d_state, d_obs, idx)
                gpu.launch_syn("adr042_syndrome2_fwd", d_state, d_syn, m[0])
            return gpu.read(d_state, STATE_EXT_SIZE)

        def rewind_from(end_buf: bytes, history):
            gpu.write(d_state, end_buf)
            for idx in reversed(range(len(history))):
                m = history[idx]
                exc, low, psi = observation_payload(*m)
                gpu.write(d_obs, INPUT_STRUCT.pack(exc, low))
                gpu.write(d_syn, INPUT_STRUCT.pack(exc, psi))
                gpu.launch_syn("adr042_syndrome2_rev", d_state, d_syn, m[0])
                gpu.launch_syn("pireus_1b_rev", d_state, d_obs, idx + 1)
            out = gpu.read(d_state, STATE_EXT_SIZE)
            r0, r1 = SYN_STRUCT.unpack(out[256:272])
            return out[:len(seed16)], r0, r1

        # Part A: O(1) Search-Free Forensic Decode on ALL 229 Single-Bound Corruptions
        end_true = run_forward(original)
        edits = bounded_single_edits(original)
        assert len(edits) == 229, f"expected 229 edits, got {len(edits)}"

        recovered_o1 = 0
        day_by_day = {m[0]: idx for idx, m in enumerate(original)}
        for idx, alt_entry in edits:
            # Tamper original at `idx` into `corrupted` so true edit needed is original[idx]
            corrupted = original[:idx] + [alt_entry] + original[idx + 1:]
            _, r0, r1 = rewind_from(end_true, corrupted)
            assert r0 != 0 and (r1 % r0 == 0)
            day_star = r1 // r0
            assert day_star in day_by_day
            d_lo, d_hi, d_ex = decode_delta_psi(r0)
            rec_idx = day_by_day[day_star]
            cd, cl, ch = corrupted[rec_idx]
            repaired_entry = (cd, cl + d_lo, ch + d_hi)
            assert d_ex == 0 and repaired_entry == original[idx]
            repaired_hist = corrupted[:rec_idx] + [repaired_entry] + corrupted[rec_idx + 1:]
            rec16, vr0, vr1 = rewind_from(end_true, repaired_hist)
            if rec16 == seed16 and vr0 == 0 and vr1 == 0:
                recovered_o1 += 1

        print(f"ADR042_MU_O1_DECODE recovered={recovered_o1}/{len(edits)} replays_per_fault=2 (vs 229 search)")
        assert recovered_o1 == len(edits) == 229

        # Part A.2: 2-day linear spoof (`Day 3 low+1` & `Day 5 low+1` -> R0=-2M, R1=-8M -> fake t*=4, d_low=-2 -> Day 4 [19, 23])
        spoof2 = original.copy()
        spoof2[1] = (original[1][0], original[1][1] + 1, original[1][2])  # Day 3: [18, 19] (exc=8 invariant)
        spoof2[3] = (original[3][0], original[3][1] + 1, original[3][2])  # Day 5: [38, 39] (exc=1 invariant)
        _, sr0, sr1 = rewind_from(end_true, spoof2)
        fake_day = sr1 // sr0
        fd_lo, fd_hi, fd_ex = decode_delta_psi(sr0)
        assert fake_day == 4 and sr1 % sr0 == 0 and fd_lo == -2 and fd_hi == 0 and fd_ex == 0
        spoof_repaired = spoof2.copy()
        d4 = spoof_repaired[2]
        spoof_repaired[2] = (d4[0], d4[1] + fd_lo, d4[2] + fd_hi)  # Day 4: [19, 23] (exc=8 invariant)
        srec16, svr0, svr1 = rewind_from(end_true, spoof_repaired)
        assert svr0 == 0 and svr1 == 0 and srec16 != seed16
        print(f"ADR042_MU_SPOOF_CAUGHT linear_fake_day={fake_day} nonlinear_pireus_mismatch=True")

        # Part B: O(1) Reversible Feistel + Discrete Clarke Adjoint Parity (`4096 x 1024` steps)
        n_traj, t_steps, pert_rad = 4096, 1024, 1
        d_clarke_out = gpu.alloc(n_traj * 32)
        gpu.launch_clarke(d_clarke_out, n_traj, t_steps, pert_rad)
        gpu_raw = gpu.read(d_clarke_out, n_traj * 32)
        gpu_rows = [struct.unpack_from("<4q", gpu_raw, i * 32) for i in range(n_traj)]
        cpu_rows = cpu_clarke_o1_oracle(n_traj, t_steps, pert_rad)
        assert len(gpu_rows) == len(cpu_rows) == n_traj

        bit_diffs = 0
        restored = 0
        excluded_zero = 0
        ambig = []
        for tid in range(n_traj):
            if gpu_rows[tid] != cpu_rows[tid]:
                bit_diffs += 1
            exp_x0 = tid * 17 + 65535
            exp_x1 = tid * 31 + 1000
            if gpu_rows[tid][0] == exp_x0 and gpu_rows[tid][1] == exp_x1:
                restored += 1
            if gpu_rows[tid][2] > 0 or gpu_rows[tid][3] < 0:
                excluded_zero += 1
            else:
                ambig.append((tid, gpu_rows[tid][2], gpu_rows[tid][3]))

        print(f"ADR042_KAPPA_CLARKE_L4 traj={n_traj} t_steps={t_steps} restored={restored}/{n_traj} cert={excluded_zero}/{n_traj} e382_caught={ambig} bit_diffs={bit_diffs} tape_bytes=0")
        assert bit_diffs == 0 and restored == n_traj and excluded_zero == 4095 and len(ambig) == 1
        print("ADR042_L4_O1_SYNDROME_AND_CLARKE_PASS")


if __name__ == "__main__":
    main()
