# GP2 native W0 on five fresh L4 panels

build.sh uses the frozen benchmarks/gpu/gp2_w0_l4.sio directly.
The original w0.patch remains available for comparison with gp2_full_l4.sio.
The native Sounio host captures six kernels, carries the prior route
in four bytes, initializes it to B at each sequence boundary and
checks that width and score stay zero. The CPU oracle still uses the
B/D routing table named policy. The Value predictor, its cubin, and
its six-field history are absent. The RP kernels and retry path stay
frozen. Production code is unchanged.

## Reproduction

Use the parent full schedule's staged LUT, solo and prefetch build
directories, a Linux x86-64 host, NVIDIA set to the CUDA toolkit root,
the pinned Madaros compiler and slurm-live. Set x to this directory,
full to the parent full receipt, and out to a new directory under full.
Use an empty working directory with 20 GiB free. The remote scratch
parent in submit.sh must exist. Shard generation uses cpu-hpc. The
five GPU jobs use one L4 on the same node, in separate allocations.

```bash
set -euo pipefail
bridge=$(realpath "$x/../../../../../../../../../../../../../../../../../remote.sh")
mkdir build "$out"
(cd build && bash "$x/build.sh" "$solo" "$prefetch")
cp build/frozen.sha "$out/"
bash "$x/generate.sh" "$lut" 2>gen.log
for c in {0..4}; do
    bash "$x/panel.sh" "$c" "$full"
    bash "$x/submit.sh" "$c" "$bridge"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
python3 -B "$x/report.py"
```

For analysis alone run the final two commands in the committed receipt.
The report requires NumPy and enabled assertions. The collector retains
the compact logs and route headers. Regenerate the multi-GiB lane maps
from the generator and oracle to verify data.sha. The original execution
overlapped CPU generation for later panels with earlier GPU submissions.
The pre-run protocol and build manifests are in the receipt.
