# End-to-end Value-W232 schedule on the L4

Use the original LUT (49138), solo (49840) and prefetch (51082)
build directories, the [parent receipt](../README.md) directory and the
CUDA 12.9.86 toolkit (NVIDIA points to the directory with include and bin).
Start in an empty directory. Set x to this directory and out to a fresh
sibling of the full receipt. The CPU oracle and the native Sounio
benchmark require Linux x86-64. The GPU job stages a static CPU generator
and the trusted local executable. Only the latter drives the GPU.

```bash
bash "$x/build.sh" "$lut" "$solo" "$prefetch"
bash "$x/panels.sh"
bash "$x/freeze.sh" "$parent"
bash "$x/submit.sh"
# After successful completion
bash "$x/collect.sh"
cp jobid seeds.csv frozen.sha data.sha *.gz "$out/"
cd "$out"
OPENBLAS_NUM_THREADS=1 python3 -B "$x/report.py"
```

To reproduce the statistics alone, run the last command from the
committed receipt. The frozen C++ oracle computes six policy fields
per batch. The CPU outputs are only used in validation. The GPU computes
the corresponding fields independently via policy.ptx generated in
prepare.py. The simplified policy-5 score uses the pinned score.hpp
table and branches. Its width is 232 only on B when votes exceed 32 and
margin is at most 342. Width zero includes the score-only age branch.

The benchmark has its own GP2 capture with two extra graph nodes.
One reissues the unchanged RP worker on a D to B retry using the
publisher's retry code as its path guard. The other predicts the next
decision after publication. The full record is cleared before the prior
decision is copied. History starts at zero per sequence. CPU history
never selects a path. Session arrays are trusted inputs of fixed size.
Maps stream to VRAM by sequence outside timing. The host keeps the maps
for later replays, with a second device copy inside the measured loop.
