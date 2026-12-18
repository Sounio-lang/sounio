# Spectral veto replay

Use the parent spec15 build directory as SPEC_BUILD. The native host
is compiled by a rebuilt MADAROS. Run from the repository root.

```bash
set -eo pipefail
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/spectral256
d=$(mktemp -d)
MADAROS="$MADAROS" bash "$p/build.sh" "$SPEC_BUILD" "$d"
cd "$d"
bash "$p/prepare.sh" dl380-dl380-proxmox 252 >prep.log & pid=$!
bash "$p/prepare.sh" dl380p-dl380p-proxmox 380 >prep2.log
wait "$pid"
a=$(awk 'NR==1{print $2}' prep.log)
b=$(awk 'NR==1{print $2}' prep2.log)
bash "$p/submit.sh" "$a" "$b" | tee final.log
id=$(head -1 final.log | cut -d= -f2)
slurm-live srun -p cpu-ops -n1 -c1 --mem=512M -t 00:04:00 -D /tmp cat "$a/run-$id/held.gz" >held.gz
python3 "$p/report.py" --extract
```

An optional positive control uses the parent diagnostic replay binary.
In a separate directory copy the new trace binary and three PTX files,
then run `bash "$p/control.sh" /path/to/diagnostic/replay`. Clones of
the original lane fill the fixed-size trace protocol. These copies are
excluded from all counts. The eight-panel plumbing check is also excluded.

The CPU generator creates matched snapshots under two unique shared
directories. Keep those directories until extraction and verification
succeed. The CPU oracle independently computes both prefix fits using
only observations through 16 and sends both pairs plus an expected flag.
The Sounio host checks its packed decision against that flag before
upload. The guard reads it from the unused first padding word at the
same branch as the original innovation test. Both baseline PTX files
are hash-checked against the frozen experiment. The guard changes only
the veto branch and flag load. No controller perturbations are active.

For each policy the host compares all 32 result words, 17 final state
words and 274 trace words per window with its CPU oracle. For rejects
the oracle also compares the state at 16, forecasts except the already
delivered sample 16, and final state with Fixed16. The two lengths are
250 and 4000. Forecast traces cover the first 250 samples in each.

The compact receipt retains all eligible rows. To regenerate the tables
from it, run `python3 "$p/report.py"` inside a copy of the receipt.
Each crossings.gz line contains the original 53 event fields followed by
three 12-field records in Fixed16, Spec, Guard order. Each record holds
seed, window, decision tag, SSE250, SSE15, delivered and conservative
squared errors at 16, action, k15, j15, k16 and j16. The log also commits
to the full score streams and inputs by SHA-256.
