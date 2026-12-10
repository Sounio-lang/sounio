"""Paired L4 comparison of two fixed SO(4) schedule variants."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from emit_ptx import A, ABI_WORDS, B
from run_l4 import Cuda, LIMIT, U64, WORD_ROW, check_outputs, compare_trace

VARIANTS = ("baseline", "cross")


def summary(fwd, rev, total):
    f, r = statistics.median(fwd), statistics.median(rev)
    return dict(forward_median_ms=f, reverse_median_ms=r,
                forward_steps_per_second=1000*total/f, reverse_steps_per_second=1000*total/r,
                forward_samples_ms=fwd, reverse_samples_ms=rev,
                roundtrip_steps_per_second=2000*total/statistics.median([a+b for a,b in zip(fwd,rev)]))


def run(root, variants=VARIANTS):
    result = dict(parity={}, benchmarks=[])
    endpoints = {}
    with Cuda() as gpu:
        result["device"] = gpu.device
        print("GPU", json.dumps(gpu.device), flush=True)
        out = gpu.alloc(250*ABI_WORDS*8)
        out_inv = gpu.alloc(250*ABI_WORDS*8)
        trace = gpu.alloc(LIMIT*WORD_ROW.size)
        null = U64(0)
        seed = (*A, B[0], 0)
        for name in variants:
            ptx = (root/f"{name}_sm89.ptx").read_bytes()
            gpu.load(ptx, name+"_")
            print(f"PTX_JIT_PASS variant={name}", flush=True)
            gpu.timed(name+"_lift_fwd", out, null, trace, LIMIT, 1)
            gpu.timed(name+"_lift_rev", out_inv, out, trace, LIMIT, 1)
            check_outputs(gpu, out_inv, 1, seed)
            digest, leak, single, batch = compare_trace(gpu, trace, root/f"{name}_cpu_trace.bin")
            check_outputs(gpu, out, 1, single)
            assert leak == 0 and batch is not None
            endpoints[name] = (single, batch)
            record = dict(ptx_sha256=hashlib.sha256(ptx).hexdigest(), physical_trace_sha256=digest,
                          forward_steps=LIMIT, reverse_steps=LIMIT,
                          forward_compared_i64_words=16*LIMIT, reverse_compared_active_i64_words=8*LIMIT,
                          initial_state_differing_i64_words=0, max_protected_readout_leak=leak)
            result["parity"][name] = record
            print(f"PARITY {name}", json.dumps(record), flush=True)

        # Distinct trajectories prevent an accidentally inert cross path from passing.
        assert result["parity"][variants[0]]["physical_trace_sha256"] != result["parity"][variants[1]]["physical_trace_sha256"]
        for index, (chains, steps) in enumerate(((1, LIMIT), (250, 4000))):
            timings = {n: ([], []) for n in variants}
            for rep in range(-1, 7):
                order = variants if rep % 2 == 0 else tuple(reversed(variants))
                for name in order:
                    f = gpu.timed(name+"_lift_fwd", out, null, null, steps, chains)
                    r = gpu.timed(name+"_lift_rev", out_inv, out, null, steps, chains)
                    check_outputs(gpu, out, chains, endpoints[name][index])
                    check_outputs(gpu, out_inv, chains, seed)
                    if rep >= 0:
                        timings[name][0].append(f)
                        timings[name][1].append(r)
            total = chains*steps
            record = dict(chains=chains, steps_per_chain=steps, samples=7,
                          **{n: summary(*timings[n], total) for n in variants})
            for i, phase in enumerate(("forward","reverse")):
                record[phase+"_paired_time_ratio"] = statistics.median(c/b for b,c in zip(
                    timings[variants[0]][i],timings[variants[1]][i]))
            result["benchmarks"].append(record)
        print("RESULT",json.dumps(result),flush=True)
        print("L4_CROSS_COMPARISON_PASS",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--variants", choices=("baseline", "cross", "interleaved", "before"),
                        nargs=2, default=VARIANTS, metavar=("CONTROL", "TREATMENT"))
    args = parser.parse_args()
    if args.variants[0] == args.variants[1]:
        parser.error("the two variants must differ")
    run(args.root, tuple(args.variants))
