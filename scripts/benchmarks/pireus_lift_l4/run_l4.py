"""Compare the whole Madaros CPU trace and time the same PTX kernels on an L4."""
from ctypes import (CDLL, POINTER, byref, cast, c_char_p, c_float, c_int,
                    c_size_t, c_uint, c_uint64, c_void_p, create_string_buffer)
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

from emit_ptx import A, ABI_WORDS, B, SEED

VOID = c_void_p
U64 = c_uint64
U32 = c_uint
I32 = c_int
LIMIT = 1_000_000
WORD_ROW = struct.Struct("<16q")
OUT_ROW = struct.Struct("<6q")


class Cuda:
    def __init__(self):
        self.dll = CDLL("libcuda.so.1")
        self.allocations = []
        self.events = []
        self.ctx = VOID()
        self.modules = []
        self.functions = {}
        signatures = {
            "cuInit": (U32,),
            "cuDeviceGet": (POINTER(I32), I32),
            "cuDeviceGetName": (VOID, I32, I32),
            "cuDeviceGetAttribute": (POINTER(I32), I32, I32),
            "cuDriverGetVersion": (POINTER(I32),),
            "cuCtxCreate_v2": (POINTER(VOID), U32, I32),
            "cuCtxDestroy_v2": (VOID,),
            "cuModuleLoadData": (POINTER(VOID), VOID),
            "cuModuleGetFunction": (POINTER(VOID), VOID, c_char_p),
            "cuModuleUnload": (VOID,),
            "cuMemAlloc_v2": (POINTER(U64), c_size_t),
            "cuMemFree_v2": (U64,),
            "cuMemcpyDtoH_v2": (VOID, U64, c_size_t),
            "cuLaunchKernel": (VOID, U32, U32, U32, U32, U32, U32, U32, VOID, POINTER(VOID), VOID),
            "cuEventCreate": (POINTER(VOID), U32),
            "cuEventRecord": (VOID, VOID),
            "cuEventSynchronize": (VOID,),
            "cuEventElapsedTime": (POINTER(c_float), VOID, VOID),
            "cuEventDestroy_v2": (VOID,),
            "cuGetErrorString": (I32, POINTER(c_char_p)),
        }
        for name, args in signatures.items():
            fn = getattr(self.dll, name)
            fn.argtypes, fn.restype = args, I32

    def call(self, name, *args):
        rc = getattr(self.dll, name)(*args)
        if rc:
            msg = c_char_p()
            self.dll.cuGetErrorString(rc, byref(msg))
            raise RuntimeError(f"{name}: {rc} ({msg.value!r})")

    def __enter__(self):
        self.call("cuInit", 0)
        dev = I32()
        self.call("cuDeviceGet", byref(dev), 0)
        name = create_string_buffer(128)
        self.call("cuDeviceGetName", name, len(name), dev)
        major, minor, version = I32(), I32(), I32()
        self.call("cuDeviceGetAttribute", byref(major), 75, dev)
        self.call("cuDeviceGetAttribute", byref(minor), 76, dev)
        self.call("cuDriverGetVersion", byref(version))
        self.device = dict(name=name.value.decode(), sm=[major.value, minor.value], driver=version.value)
        assert self.device["name"].strip() == "NVIDIA L4" and self.device["sm"] == [8,9], self.device
        self.call("cuCtxCreate_v2", byref(self.ctx), 0, dev)
        return self

    def __exit__(self, kind, value, tb):
        for event in reversed(self.events):
            self.dll.cuEventDestroy_v2(event)
        for ptr in reversed(self.allocations):
            self.dll.cuMemFree_v2(ptr)
        for module in reversed(self.modules):
            self.dll.cuModuleUnload(module)
        if self.ctx:
            self.dll.cuCtxDestroy_v2(self.ctx)

    def alloc(self, size):
        ptr = U64()
        self.call("cuMemAlloc_v2", byref(ptr), size)
        self.allocations.append(ptr)
        return ptr

    def load(self, ptx, prefix=""):
        buf = create_string_buffer(ptx + b"\0")
        module = VOID()
        self.call("cuModuleLoadData", byref(module), buf)
        self.modules.append(module)
        for name in ("lift_fwd","lift_rev"):
            fn = VOID()
            self.call("cuModuleGetFunction", byref(fn), module, name.encode())
            self.functions[prefix + name] = fn
        if not self.events:
            for _ in range(2):
                event = VOID()
                self.call("cuEventCreate", byref(event), 0)
                self.events.append(event)

    def read(self, ptr, offset, size):
        buf = create_string_buffer(size)
        self.call("cuMemcpyDtoH_v2", buf, ptr.value + offset, size)
        return buf.raw

    def timed(self, name, output, source, trace, steps, chains):
        n, batch = U32(steps), U32(chains)
        params = (VOID * 5)(*(cast(byref(x),VOID) for x in (output,source,trace,n,batch)))
        start, end = self.events
        self.call("cuEventRecord", start, None)
        self.call("cuLaunchKernel", self.functions[name], (chains+31)//32, 1, 1,
                  32, 1, 1, 0, None, params, None)
        self.call("cuEventRecord", end, None)
        self.call("cuEventSynchronize", end)
        ms = c_float()
        self.call("cuEventElapsedTime", byref(ms), start, end)
        return ms.value


def cd_sigma(a, b, bits=4):
    if a == 0 or b == 0:
        return 1
    if bits <= 1:
        return -1
    half = 1 << (bits-1)
    x,y = a % half,b % half
    if a < half:
        return cd_sigma(x,y,bits-1) if b < half else cd_sigma(y,x,bits-1)
    if b < half:
        return cd_sigma(x,y,bits-1) if y == 0 else -cd_sigma(x,y,bits-1)
    return -cd_sigma(y,x,bits-1) if y == 0 else cd_sigma(y,x,bits-1)


def doubled_endpoint(physical):
    return tuple(physical[i] + sign*physical[i^9] for i,sign in zip((6,4,5,7),(-1,1,-1,1))) + (physical[6]+physical[15],0)


def compare_trace(cuda, trace, cpu):
    entries = [(3^k,10^k,cd_sigma(3,3^k),cd_sigma(10,10^k)) for k in range(16)]
    seed_readout = [l*SEED[i]+r*SEED[j] for i,j,l,r in entries]
    digest = hashlib.sha256()
    first, sum_drive, max_leak = 0, 0, 0
    batch_endpoint = None
    with cpu.open("rb") as f:
        while first < LIMIT:
            take = min(32768, LIMIT-first)
            size = take*WORD_ROW.size
            gpu = cuda.read(trace, first*WORD_ROW.size, size)
            cpu_bytes = f.read(size)
            if gpu != cpu_bytes:
                index = next(i for i,(a,b) in enumerate(zip(gpu,cpu_bytes)) if a != b)
                raise AssertionError(f"CPU/GPU byte mismatch at step {first+index//128}, byte {index%128}")
            digest.update(gpu)
            for t,physical in enumerate(WORD_ROW.iter_unpack(gpu),first):
                sum_drive += ((t*5)&7)-3
                for k,(i,j,l,r) in enumerate(entries):
                    expected = seed_readout[k] + (2*sum_drive if k in (5,12) else 0)
                    max_leak = max(max_leak,abs(l*physical[i]+r*physical[j]-expected))
                if t == 3999:
                    batch_endpoint = doubled_endpoint(physical)
            first += take
        assert not f.read(1)
    return digest.hexdigest(), max_leak, doubled_endpoint(physical), batch_endpoint


def check_outputs(cuda, out, n, endpoint):
    rows = OUT_ROW.iter_unpack(cuda.read(out,0,n*ABI_WORDS*8))
    assert all(row == endpoint for row in rows)


def main():
    root = Path(sys.argv[1])
    ptx = (root/"lift_sm89.ptx").read_bytes()
    with Cuda() as gpu:
        print("GPU",json.dumps(gpu.device),flush=True)
        gpu.load(ptx)
        print("PTX_JIT_PASS",flush=True)
        out = gpu.alloc(250*ABI_WORDS*8)
        out_inv = gpu.alloc(250*ABI_WORDS*8)
        trace = gpu.alloc(LIMIT*WORD_ROW.size)
        null = U64(0)
        seed = (*A,B[0],0)
        trace_forward = gpu.timed("lift_fwd",out,null,trace,LIMIT,1)
        trace_reverse = gpu.timed("lift_rev",out_inv,out,trace,LIMIT,1)
        check_outputs(gpu,out_inv,1,seed)
        h, leak, single_end, batch_end = compare_trace(gpu,trace,root/"cpu_trace.bin")
        check_outputs(gpu,out,1,single_end)
        assert leak == 0 and batch_end is not None
        cert = dict(forward_steps=LIMIT, reverse_steps=LIMIT, forward_compared_i64_words=16*LIMIT,
                    reverse_compared_active_i64_words=8*LIMIT, reverse_complement_slots_constant=8,
                    initial_state_differing_i64_words=0,
                    max_protected_readout_leak=leak, physical_trace_sha256=h,
                    trace_forward_ms=trace_forward, trace_reverse_ms=trace_reverse)
        print("PARITY",json.dumps(cert),flush=True)

        benchmarks = []
        for chains,steps,expected in ((1,LIMIT,single_end),(250,4_000,batch_end)):
            gpu.timed("lift_fwd",out,null,null,steps,chains)
            gpu.timed("lift_rev",out_inv,out,null,steps,chains)
            fwd, rev = [], []
            for _ in range(7):
                fwd.append(gpu.timed("lift_fwd",out,null,null,steps,chains))
                rev.append(gpu.timed("lift_rev",out_inv,out,null,steps,chains))
                check_outputs(gpu,out,chains,expected)
                check_outputs(gpu,out_inv,chains,seed)
            steps_all = chains*steps
            benchmarks.append(dict(chains=chains, steps_per_chain=steps, samples=7,
                 forward_median_ms=statistics.median(fwd), reverse_median_ms=statistics.median(rev),
                 forward_steps_per_second=1000*steps_all/statistics.median(fwd),
                 reverse_steps_per_second=1000*steps_all/statistics.median(rev),
                 roundtrip_steps_per_second=2000*steps_all/statistics.median([f+r for f,r in zip(fwd,rev)]),
                 forward_samples_ms=fwd, reverse_samples_ms=rev))
        print("RESULT",json.dumps(dict(device=gpu.device,ptx_sha256=hashlib.sha256(ptx).hexdigest(),
                                       parity=cert,benchmarks=benchmarks)),flush=True)
        print("L4_LIFT_BENCHMARK_PASS",flush=True)


if __name__ == "__main__":
    main()
