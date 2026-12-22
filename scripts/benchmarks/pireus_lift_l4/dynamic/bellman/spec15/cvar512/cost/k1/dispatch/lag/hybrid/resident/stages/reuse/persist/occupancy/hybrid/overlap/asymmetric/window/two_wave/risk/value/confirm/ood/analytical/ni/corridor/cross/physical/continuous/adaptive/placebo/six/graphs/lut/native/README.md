# GP2 Warp native replay on sm_89

The entry point is benchmarks/gpu/gp2_l4.sio. It loads a **trusted local**
libfixture.so from the working directory. Build and run in a private
directory. The library is the frozen benchmark with two comparison slots
replaced. It owns allocation, data, streams, argument lifetimes, graph
storage and destruction, the CPU oracle, rotations and CUDA events.
The native entry supplies gp2_dispatch from stdlib/hetero/cuda_gp2.sio.
That function issues the five kernels, joins streams, checks priorities,
instantiates and uploads graphs, and submits replays. It uses the driver
function table in the packet. The fixture needs the graph API for its
reference arms even when the tested dispatch uses the fallback.

The packet is an internal Linux x86-64 LP64 ABI. Keep caller-owned
buffers, function handles, launch dimensions and captured arguments
stable for each of the six modes. Prepare a new zeroed cache entry when
any of them changes. Phase zero checks the mandatory function table
and permits direct submission if graph symbols are absent. Phase one
uses the prepared graph or issues direct commands. Treat a nonzero
status as fatal for the current packet. The runtime does not retry after
a failed launch. The bridge protects the C++ caller from the bootstrap's
internal register convention.

## Reproduce

Set root to this worktree, x to this directory, b to the original
[49138 build](../README.md) and NVIDIA to a toolkit with bin/ptxas and
include/cuda.h. Materialize bin/madaros-linux-x86_64 from the pinned
gzip if needed. Start in an empty build directory.

```bash
bash "$x/build.sh" "$b"
mkdir smoke
cp native smoke/
g++ -O3 -shared -fPIC "$x/test_bridge.cpp" -o smoke/libfixture.so
(cd smoke && timeout 5 ./native)
bash "$x/submit.sh"
# After completion
bash "$x/collect.sh"
```

Build uses a narrow entry to compile the actual GP2 backend emitter with
the pinned Madaros. Both PTX streams and both assembled cubins must match
the original Warp files byte for byte. check_cli.sh separately tests a
compiler rebuilt from the repository seed in a scratch tree containing
self-hosted, stdlib, bin/souc-lean-single-x86_64 and the two frozen Warp
PTX files. The new flags are --emit-gp2-warp and --profile-probe.

For analysis, mirror the receipt tree with the previous LUT receipts
in its parent. Put job.log, logs.sha, the five compressed logs, build.sha,
sources.sha, protocol.sha, tested.sha, routes.csv and a copy of the parent
seeds.csv in the new receipt directory. Run the following from there.

```bash
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

Raw arm order is D0, GP2, Native, Warp, Fallback, D5. Warp is the
unmodified comparison path inside the paired fixture. Fallback forces
the begin-capture slot to zero. It retains the native probe, two streams,
early launch and −2 priority. No LUT is used by these three arms.
The time between ready and end excludes preparation, input restoration
and argument packing. Diagnostic releases are relative to the first
worker entry, separate from the probe's own duration. Neither metric
measures host wall time. Replays condition on previous B, Value W232 and
Distance W0. Each family resamples 32 complete sequences in each of
20000 paired draws. The three direct comparison contrasts are reported
with marginal percentile intervals.
