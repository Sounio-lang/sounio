# Full-grid I confirmation and StartD entry reuse

Use the [J build](../README.md) and [W0 build](../../../../../../../../README.md).
The frozen J executable resolves four slots in order. N uses the original
IndirectStartD. R occupies CoopW. I uses Initial. S occupies Final.
The two replacement cubins have these names for compatibility with
the native host. All four graphs still have six nodes.

## Reproduction

Set x to this directory, w0 to the W0 benchmark directory, ref to the
original W0 receipt, j to the frozen J build, jref to its receipt and
bridge to the same remote.sh used for J. Use absolute paths. Copy the
fresh W0 build to build in an empty scratch root with 20 GiB available.
Set lut to the parent LUT build and out to a new directory under jref.
Use CUDA 13.3 for NVIDIA, with the target headers under targets/x86_64-linux.
Set old to the CUDA 12.9 ptxas executable.

```bash
set -euo pipefail
mkdir "$out"
(cd build && bash "$x/build.sh" "$j" "$jref" &&
    bash "$x/check_code.sh" "$NVIDIA/bin/ptxas" "$old" >"$out/code.txt")
cp build/{assembly.txt,sources.sha,frozen.sha,reuse.sha} "$out/"
cp build/{spec.cpp,features.inc,*.hpp} .
bash "$x/generate.sh" "$lut" 2>gen.log
sha256sum generator.cpp offset.cpp generate >"$out/generation.sha"
for c in {0..4}; do
    bash "$x/panel.sh" "$c" "$ref/.."
    mkdir "$out/$c"
    cp "$c"/{panel.sha,data.sha,seeds.csv} "$out/$c/"
    for f in groups oracle.log; do gzip -cn "$c/$f" >"$out/$c/$f.gz"; done
    bash "$x/submit.sh" "$c" "$bridge"
done
bash "$x/../collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
OPENBLAS_NUM_THREADS=2 python3 -B "$x/report.py"
```

The last two commands reproduce the analysis offline in the archived
receipt. The original run pipelined generation, submission and collection
in panel order. The seed checks also need the original W0 inventories.
The CPU oracle changes only RNG seeds. The job recomputes groups, bank,
lane IDs and reference log and compares hashes before running finalj.

R moves the previous-route exit below the acquire and broadcast. The two
loads can issue independently, with extra work on prior B. S retains the
previous-route guard and reads the published word directly in each lane.
This removes a shuffle and increases the logical number of acquires.
A lane that reads pending must still poll at sample 16. The decision
changes once from pending to B or D in each replay. There is no collective
in the divergent tail. Neither path caches a decision across batches.
