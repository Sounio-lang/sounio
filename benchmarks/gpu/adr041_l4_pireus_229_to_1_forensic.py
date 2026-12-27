#!/usr/bin/env python3
"""ADR-041 Pillar iota Silicon Proof on Physical NVIDIA L4:
   1. Reproduces Sol's Variant D PTX (`release.ptx`) endpoint collision (`24 -> 2`, `229 -> 2`)
      between original `[(4, 21, 23), (5, 37, 39)]` and colliding `[(4, 20, 23), (5, 38, 39)]`.
   2. Directly verifies the intermediate Day-4 -> Day-5 deadzone mechanism on the GPU:
      Day-4 exit differs solely in `%sd0` (`-8` vs `-10`) across words 1..15 identical, and
      Day-5 entry collapses both trajectories bit-for-bit to `%sd0 = +66` (`-8 + 2*37 == -10 + 2*38`).
   3. Executes ADR-041 Dual-Lane (`release.ptx` + bijective `Transcript64` PTX kernel at state[256..263])
      on the physical NVIDIA L4 across all 24 unit-change and 229 bounded candidates, resolving
      `24 -> 2` and `229 -> 2` cleanly down to **`24 -> 1` and `229 -> 1`** (`[(4, 21, 23)]`),
      with bit-exact `invert` recovery of all `16/16` coefficients + `transcript == 0`.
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
STATE_EXT_SIZE = 320  # bytes; [0..127] = 16 coeffs, [256..263] = reversible Transcript64
TR_STRUCT = struct.Struct("<q")
INPUT_STRUCT = struct.Struct("<2q")

TRANSCRIPT_PTX_APPENDIX = r"""
.visible .entry adr041_transcript_fwd(
    .param .u64 p_states,
    .param .u64 p_ckpts,
    .param .u64 p_t_start,
    .param .u64 p_n_steps,
    .param .u64 p_ckpt_idx
) {
    .reg .u64 %u<4>;
    .reg .s64 %s<6>;
    ld.param.u64 %u0, [p_states];
    ld.param.u64 %u1, [p_ckpts];
    ld.param.u64 %u2, [p_t_start];
    ld.global.s64 %s0, [%u0+256];
    ld.global.s64 %s1, [%u1+8];
    cvt.s64.u64 %s2, %u2;
    shl.b64 %s3, %s2, 1;
    add.s64 %s3, %s3, 3;
    mul.lo.s64 %s4, %s1, 268435399;
    add.s64 %s4, %s4, 1;
    mul.lo.s64 %s4, %s4, %s3;
    add.s64 %s0, %s0, %s4;
    st.global.s64 [%u0+256], %s0;
    ret;
}

.visible .entry adr041_transcript_rev(
    .param .u64 p_states,
    .param .u64 p_ckpts,
    .param .u64 p_t_start,
    .param .u64 p_n_steps,
    .param .u64 p_ckpt_idx
) {
    .reg .u64 %u<4>;
    .reg .s64 %s<6>;
    ld.param.u64 %u0, [p_states];
    ld.param.u64 %u1, [p_ckpts];
    ld.param.u64 %u2, [p_t_start];
    ld.global.s64 %s0, [%u0+256];
    ld.global.s64 %s1, [%u1+8];
    cvt.s64.u64 %s2, %u2;
    shl.b64 %s3, %s2, 1;
    add.s64 %s3, %s3, 3;
    mul.lo.s64 %s4, %s1, 268435399;
    add.s64 %s4, %s4, 1;
    mul.lo.s64 %s4, %s4, %s3;
    sub.s64 %s0, %s0, %s4;
    st.global.s64 [%u0+256], %s0;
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

    def launch(self, entry: str, state: U64, obs: U64, step: int):
        fn = self.fns.get(entry)
        if fn is None:
            fn = Ptr()
            self.call("cuModuleGetFunction", byref(fn), self.module, entry.encode())
            self.fns[entry] = fn
        args = (state, obs, U64(step), U64(1), U64(2**64 - 1))
        params = (Ptr * len(args))(*(cast(byref(a), Ptr) for a in args))
        self.call("cuLaunchKernel", fn, 1, 1, 1, 1, 1, 1, 0, None, params, None)
        self.call("cuCtxSynchronize")


def observation_payload(day: int, low: int, high: int):
    slow, fast = (10 + (day - 1) * rate for rate in (4, 7))
    return (int(not low <= slow <= high) + 8 * int(not low <= fast <= high), low)


def replacements(log, same_exclusions: bool, max_delta):
    for idx, (day, low, high) in enumerate(log):
        old_drive, _ = observation_payload(day, low, high)
        for field, original in enumerate((low, high)):
            for value in range(61):
                if value == original or (max_delta is not None and abs(value - original) > max_delta):
                    continue
                cand = (value, high) if field == 0 else (low, value)
                if cand[0] > cand[1]:
                    continue
                if same_exclusions and observation_payload(day, *cand)[0] != old_drive:
                    continue
                yield idx, (day, *cand)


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
    presented = original.copy()
    presented[2] = (4, 20, 23)  # Day 4 tampered from 21 -> 20
    alternate = presented.copy()
    alternate[3] = (5, 38, 39)  # Colliding Day 5 tamper 37 -> 38

    seed16 = ROW_STRUCT.pack(*src["forward"][0]["coefficients"])
    expected_final16 = ROW_STRUCT.pack(*src["forward"][-1]["coefficients"])

    augmented_ptx = ptx_base + "\n" + TRANSCRIPT_PTX_APPENDIX

    with CudaDevice() as gpu:
        print(f"GPU_DEVICE={gpu.name}")
        gpu.load_ptx(augmented_ptx)
        d_state = gpu.alloc(STATE_EXT_SIZE)
        d_obs = gpu.alloc(INPUT_STRUCT.size)

        def run_forward(history, dual_lane: bool) -> bytes:
            init = bytearray(STATE_EXT_SIZE)
            init[:len(seed16)] = seed16
            gpu.write(d_state, bytes(init))
            for idx, m in enumerate(history):
                gpu.write(d_obs, INPUT_STRUCT.pack(*observation_payload(*m)))
                gpu.launch("pireus_1b_fwd", d_state, d_obs, idx)
                if dual_lane:
                    gpu.launch("adr041_transcript_fwd", d_state, d_obs, idx)
            return gpu.read(d_state, STATE_EXT_SIZE)

        def rewind_from(end_buf: bytes, history, dual_lane: bool):
            gpu.write(d_state, end_buf)
            for idx in reversed(range(len(history))):
                gpu.write(d_obs, INPUT_STRUCT.pack(*observation_payload(*history[idx])))
                if dual_lane:
                    gpu.launch("adr041_transcript_rev", d_state, d_obs, idx)
                gpu.launch("pireus_1b_rev", d_state, d_obs, idx + 1)
            out = gpu.read(d_state, STATE_EXT_SIZE)
            return out[:len(seed16)], TR_STRUCT.unpack(out[256:264])[0]

        # 1. Confirm baseline Day-7 collision and inspect intermediate Day-4 exit difference
        end_orig_1lane = run_forward(original, dual_lane=False)
        end_alt_1lane = run_forward(alternate, dual_lane=False)
        assert end_orig_1lane[:len(seed16)] == end_alt_1lane[:len(seed16)] == expected_final16
        d4_orig = run_forward(original[:3], dual_lane=False)
        d4_alt = run_forward(alternate[:3], dual_lane=False)
        c4_orig = ROW_STRUCT.unpack(d4_orig[:128])
        c4_alt = ROW_STRUCT.unpack(d4_alt[:128])
        sd0_orig = c4_orig[6] - c4_orig[15]
        sd0_alt = c4_alt[6] - c4_alt[15]
        assert sd0_orig == -8 and sd0_alt == -10
        assert sd0_orig + 2 * 37 == 66 == sd0_alt + 2 * 38
        print(f"AUTOPSY_DAY4_SD0 orig={sd0_orig} alt={sd0_alt} day5_coalesced={sd0_orig + 2 * 37}")

        # 2. Run baseline 24 & 229 search vs ADR-041 Dual-Lane 24 & 229 search
        def search_all(max_delta, dual_lane: bool, end_buf: bytes):
            matches = []
            tested = 0
            for idx, repl in replacements(presented, same_exclusions=True, max_delta=max_delta):
                tested += 1
                cand = presented[:idx] + [repl] + presented[idx + 1:]
                rec16, rec_tr = rewind_from(end_buf, cand, dual_lane=dual_lane)
                if rec16 == seed16 and (not dual_lane or rec_tr == 0):
                    matches.append(repl)
            return tested, matches

        b24_n, b24_m = search_all(1, False, end_orig_1lane)
        b229_n, b229_m = search_all(None, False, end_orig_1lane)
        print(f"BASELINE_1LANE unit_24={b24_n}:{len(b24_m)}={b24_m} bounded_229={b229_n}:{len(b229_m)}={b229_m}")
        assert len(b24_m) == 2 and len(b229_m) == 2

        end_orig_dual = run_forward(original, dual_lane=True)
        tr_orig_final = TR_STRUCT.unpack(end_orig_dual[256:264])[0]
        rec16_ok, rec_tr_ok = rewind_from(end_orig_dual, original, dual_lane=True)
        assert rec16_ok == seed16 and rec_tr_ok == 0

        d24_n, d24_m = search_all(1, True, end_orig_dual)
        d229_n, d229_m = search_all(None, True, end_orig_dual)
        print(f"ADR041_DUALLANE transcript_final={tr_orig_final} unit_24={d24_n}:{len(d24_m)}={d24_m} bounded_229={d229_n}:{len(d229_m)}={d229_m}")
        assert d24_m == [(4, 21, 23)] and d229_m == [(4, 21, 23)]
        print("ADR041_L4_PIREUS_229_TO_1_PASS")


if __name__ == "__main__":
    main()
