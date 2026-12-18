# Reproduction

Run from the repository root, with MADAROS pointing to the rebuilt
compiler and SPEC_BUILD containing the parent spec15 frozen inputs.

```bash
set -eo pipefail
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15/cvar512
d=$(mktemp -d)
MADAROS="$MADAROS" bash "$p/build.sh" "$SPEC_BUILD" "$d"
cd "$d"
pids=()
for pair in "dl380-dl380-proxmox 1020 64" "dl380p-dl380p-proxmox 1148 64" \
            "r740b-r740b-proxmox 1276 48" "gpuorangefs-multi-r740-proxmox 1404 48"; do
    set -- $pair
    bash "$p/prepare.sh" "$@" >"prep$2.log" &
    pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
mapfile -t dirs < <(awk '/^[0-9]+ \/orangefs/{print $2}' prep*.log)
test "${#dirs[@]}" = 4
bash "$p/compact.sh" "${dirs[@]}"
bash "$p/submit.sh" "${dirs[@]}" | tee final.log
id=$(head -1 final.log | cut -d= -f2)
slurm-live srun -p cpu-ops -n1 -c1 --mem=512M -t 00:05:00 -D /tmp cat "${dirs[0]}/run-$id/held.gz" >held.gz
python3 "$p/report.py"
OPENBLAS_NUM_THREADS=1 python3 "$p/paired.py"
python3 "$p/test_stats.py"
```

The last three commands also run in a copy of the compact receipt.
Preparation uses the frozen CPU generator to identify all crossings.
The packer matches each event to its panel, seed, length, noise and
window before gathering the corresponding state and input. Only those
eligible events run on GPU. The last partial batch of each length pads
by repeating valid lanes. Repeats are checked and excluded from scores.

The Madaros host checks the original two vetoes against the CPU oracle.
The second unused i16 input word carries the age-16 fit, k and horizon.
The GPU kernel branches at the original acceptance point. It starts the
two controllers independently from the current prefix, rotates only the
16 prefix observations, keeps signed excess losses in a 16-register
descending insertion sort and compares the sum directly to k times
the saving. The CPU independently replays the unmodified recurrence for
each prefix path and sorts its scores. The host compares both integers
as well as the original trace, 32 result words and 17 final state words.
Every rejected trajectory is checked against Fixed16 at the boundary,
through forecast 250 except the paid prediction at 16, and at the final
state after 250 or 4000 samples.

The held.gz stream begins with 53-field parent events followed by 12
score blocks sorted stably by length. Each row holds seed, window,
decision tag, SSE250, SSE15, delivered and shadow squared errors at 16,
action, top-k sum and scaled saving. The two last fields are zero when
the CVaR branch was skipped. decisions.csv lists additional vetoes only
among eligible two-veto acceptances. Negative delta_sse_if_veto means a
rollback helped. Supplementary pointwise 95% intervals on C use 10,000
resamples of complete panels (seed 10201531), with ES99 recalculated on
each draw. No correction for multiple comparisons or winner selection.
