# Paired native W0 versus W0 with shadow Value

Use the parent W0 build directory and five preserved W0 job directories
in cohort order. The submitter creates a new scratch directory with
read-only use of the original inputs through symlinks. It checks the
parent receipt's SHA-256 manifests on the worker. If necessary, regenerate
the W0 panels with the parent harness first. Use the same toolkit, Slurm
bridge, compiler and host environment as the parent. Set x to this
directory and out to a fresh sibling of the paired receipt.

From an empty working directory with the five original job directories
in the shell array original, run

```bash
set -euo pipefail
mkdir build "$out"
(cd build && bash "$x/build.sh" "$w0_build")
cp build/pair.sha "$out/"
for c in {0..4}; do
    bash "$x/submit.sh" "$bridge" "${original[c]}" "$c"
done
bash "$x/collect.sh" "$bridge" "$out"
cd "$out"
sha256sum -c logs.sha
python3 -B "$x/report.py"
```

To reproduce the statistics from the archived data use only the last
two commands in the paired receipt. `history.cpp`
evaluates the original policy 5 decision tree on CPU warp counts.
The build uses the original Value cubin hash. `paired.sio` is generated
by applying paired.patch to the frozen native W0. Both arms use the same
buffers and the same W0 prior route. The seventh kernel computes a prediction
but never changes the executed width. Both arms clear the shadow buffer
and wait before starting the timer. Each timing row records sequence,
batch count, repetition, arm, graph index, device ns and wall ns.
Graphs 0 and 3 are native. Graphs 1 and 2 include Value. Graph index
denotes capture order, with no assumption about hardware placement.
