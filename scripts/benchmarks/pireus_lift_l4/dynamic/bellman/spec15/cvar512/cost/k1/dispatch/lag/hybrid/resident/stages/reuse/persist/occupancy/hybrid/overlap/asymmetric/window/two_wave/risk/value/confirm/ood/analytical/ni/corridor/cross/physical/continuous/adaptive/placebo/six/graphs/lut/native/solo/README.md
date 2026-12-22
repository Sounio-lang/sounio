# Standalone GP2 replay

From an empty working directory, set x to this directory, w to the
[49331 build](../README.md) and NVIDIA to the CUDA toolkit containing
bin/ptxas and include/cuda.h. Use the repository's pinned x86-64 Madaros.
Run the following commands.

```bash
bash "$x/build.sh" "$w"
readelf -d solo
bash "$x/submit.sh"
```

The build runs an external CPU oracle on the frozen inputs. Only the
ELF, data and cubins are staged on the L4. The host expects the exact
trusted input sizes and layout produced by oracle.py. The full command
is `cat groups bank ids | ./solo`. Use `./solo --once` with the same
input to issue all selected batches with one final fence. The Slurm
script concatenates the files before timing to remove pipe scheduling.

The bank contains one 3272-byte record per unique input. Each record
holds the original 640 bytes including the two precomputed metadata
fields, 136 bytes of expected prefix state and 2496 bytes of full CPU
results. The first two maps in ids are controls, followed by 1935 maps
of 65536 uint16 IDs. groups holds the sequence, tick, route and four
expected warp counts in seven 64-bit words for each map. The panel
kernel materializes lane inputs and the GP2 snapshot on the GPU.
The same kernel in verification mode compares each state word, the
defined output fields and trace words against the CPU bank. Timed
prefixes load 18 of 252 samples. The full controls load all samples.

The steady-state comparison uses graph replay with synchronization
between batches, graph replay with one fence per selected sequence,
and direct issue with one fence per selected sequence. All use the
same ordering within each sequence. Each sequence gets one warmup
and twelve measured rounds, covering all six arm permutations twice.
CUDA events and CLOCK_MONOTONIC time the same region. The host interval
includes event submission, driver calls and the final wait. Their
difference cannot identify total CPU work because host and device overlap.

The session owns all allocations and handles until process exit.
Each capture is released before changing its mode. A missing graph
API is simulated during direct preparation. This comparison executable
requires the graph APIs to run the other two arms.

To reproduce the paired summaries, run report.py from the receipt
directory. The pilot used the same timed loop before adding --once.
The report checks all selections against the parent receipt, retaining
the six-family paired bootstrap and the original conditional scope.
