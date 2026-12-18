# Rebuild and launch

Use the existing Bellman directory from the earlier experiment as
the first argument. It supplies dev.csv, wait.ptx, fixed.ptx,
final/counterfactual.ptx, the native Sounio hosts and panel generator.
The build fits Risk only and checks all binary hashes. The matched
reader takes a new starting panel. The prior 8RB PTX must compare
byte for byte. The native runtime uses no Python.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/risk64
d=$(mktemp -d)
bash "$p/build.sh" /tmp/bell9 "$d"
cd "$d"
bash src/submit.sh held
bash src/submit.sh speed
OPENBLAS_NUM_THREADS=1 python3 "$p/analyze.py"
```

The reporter reuses the preceding confirmation's hash and log
verification with explicit panel ranges and policy order. The C++
and PTX decisions are checked independently against the stored
trees. See the accompanying receipt for replay without GPU access.
