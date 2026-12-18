# Reproduction

From the repository root with MADAROS pointing to a rebuilt compiler
and SPEC_BUILD holding the parent spec15 build, run the following.
The four CPU jobs can also run concurrently. Keep directories in
ascending panel order. Only start the GPU replay once the shared input
is accessible. Each batch waits for its own checksum file.

```bash
set -eo pipefail
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/factor512
d=$(mktemp -d)
MADAROS="$MADAROS" bash "$p/build.sh" "$SPEC_BUILD" "$d"
cd "$d"
bash "$p/prepare.sh" dl380-dl380-proxmox 508 64 >prep508.log &
pid1=$!
bash "$p/prepare.sh" dl380p-dl380p-proxmox 636 64 >prep636.log &
pid2=$!
bash "$p/prepare.sh" r740b-r740b-proxmox 764 48 >prep764.log &
pid3=$!
bash "$p/prepare.sh" gpuorangefs-multi-r740-proxmox 892 48 >prep892.log
wait "$pid1"
wait "$pid2"
wait "$pid3"
mapfile -t dirs < <(awk '/^[0-9]+ \/orangefs/{print $2}' prep*.log)
test "${#dirs[@]}" = 4
bash "$p/submit.sh" "${dirs[@]}" | tee final.log
id=$(head -1 final.log|cut -d= -f2)
slurm-live srun -p cpu-ops -n1 -c1 --mem=512M -t 00:06:00 -D /tmp cat "${dirs[0]}/run-$id/held.gz" >held.gz
python3 "$p/report.py" --extract
OPENBLAS_NUM_THREADS=1 python3 "$p/paired.py"
```

The two baseline PTX files are checked against the parent manifest.
The remaining three arms run the same guard PTX with separate policy
inputs. An independent C++ prefix replay supplies the coefficients,
observations 15 and 16 and the conservative squared error at 16.
Sounio packs the flag into an unused i16 word before upload and checks
it against the C++ implementation. PTX consumes the flag only at the
acceptance branch. The CPU reference verifies that the supplied shadow
error matches the one encountered in the full replay.

Each of the 64 batches contains eight panels and five policy launches
of the native host. Each host invocation checks 64 GPU windows, with
256 lanes at length 250 or 250 lanes at length 4000. Every lane checks
32 result words, 17 final state words and 274 trace words including
the state after 16 and forecasts through 250. On rollback the reference
also checks equality with Fixed16, excluding the paid prediction at 16.

The compact crossings.gz retains 53 event fields then five groups of
14 fields (Fixed16, Spec, Spectral, Forced, Both). Each group contains
seed, window, tag, SSE250, SSE15, delivered and shadow squared errors
at 16, action, k15, j15, k16, j16, y15 and y16. The full score hashes
and input hashes are in final.log. Extraction verifies noncrossing
equality and seed order before compacting. In a copy of the receipt,
run report.py without --extract and paired.py to reproduce the tables.
The supplementary C intervals are paired percentile intervals over
10,000 draws of 512 whole panels with replacement (seed 42129).
The tail is recomputed on every draw. No multiplicity adjustment.
