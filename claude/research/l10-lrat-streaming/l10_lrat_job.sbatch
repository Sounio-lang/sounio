#!/usr/bin/env bash
#SBATCH --job-name=l10-lrat-codex
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=72:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/home/devsounio/.paradev/worktrees/Sounio/wip/l10-lrat-codex
# Frozen predictions: L1 fixed-array w4 capacity failure; L2 checker agreement plus >=1000 seeded mutations;
# L3 log-log checker-time/H slope 1.0+-0.2; L4 Sounio/twin <=30x; L5 linear live-clause RSS, <=8GiB;
# L6 first solver-dominated adder width and proof size. A1: L7 S/I1 UNSAT all r within 2h and H~r;
# L8 S/I2 superlinear with r64 not solved within 2h (confidence 60%); L9 SHA checker/H slope 1.0+-0.2;
# L10 agreement on every SHA proof and >=500 seeded SHA mutations. No result is inferred from a timeout.

set -u -o pipefail
repo="$SLURM_SUBMIT_DIR"
[ -n "$repo" ] || repo="$PWD"
root=/var/lib/cephfs-slurm/training/claude/l10-lrat-codex
run="$root/r-$SLURM_JOB_ID"
work="/tmp/l10-lrat-$SLURM_JOB_ID"
home="$work/home"
mkdir -p "$run/logs" "$run/anomalies" "$work/instances" "$work/proofs" "$work/mutations" "$home"
exec > >(tee "$run/r-job.log") 2>&1

worst_rc=0
record_rc() {
    local rc="$1"
    if [ "$rc" -gt "$worst_rc" ]; then worst_rc="$rc"; fi
}
source_commit="$(git -C "$repo" rev-parse HEAD 2>/dev/null || printf 'UNKNOWN')"
source_dirty="$(git -C "$repo" diff --quiet HEAD -- >/dev/null 2>&1; echo $?)"
node="$(hostname -s)"
partition="$SLURM_JOB_PARTITION"; [ -n "$partition" ] || partition=cpu-hpc
qos="$SLURM_JOB_QOS"; [ -n "$qos" ] || qos=normal
printf 'r-commit=%s\nr-node=%s\nr-partition=%s\nr-qos=%s\nr-source_dirty=%s\n' \
    "$source_commit" "$node" "$partition" "$qos" "$source_dirty" | tee "$run/r-job-metadata.txt"
git -C "$repo" show -s --format='r-commit_subject=%s%n r-commit_author=%an <%ae>' HEAD >> "$run/r-job-metadata.txt" 2>&1 || true

export HOME="$home"
export TMPDIR="$work/tmp"
export SOUNIO_STDLIB_PATH="$repo/stdlib"
mkdir -p "$TMPDIR"
cadical="$root/cadical-e4d9bd93af444c6575a908a24da2c4130cb2a1c7"
if [ ! -x "$cadical" ]; then echo 'r-fatal missing staged CaDiCaL binary'; exit 90; fi

g++ -std=c++23 -Werror "$repo/claude/research/l10-lrat-streaming/instance_generator.cpp" -o "$work/instance-generator"
rc=$?; record_rc "$rc"; echo "r-build-generator rc=$rc"
g++ -std=c++23 -Werror "$repo/claude/research/l10-lrat-streaming/lrat_twin.cpp" -o "$work/lrat-twin"
rc=$?; record_rc "$rc"; echo "r-build-twin rc=$rc"
g++ -std=c++23 -Werror "$repo/claude/research/l10-lrat-streaming/lrat_mutate.cpp" -o "$work/lrat-mutate"
rc=$?; record_rc "$rc"; echo "r-build-mutator rc=$rc"
"$repo/bin/souc" compile "$repo/claude/research/l10-lrat-streaming/lrat_streaming_cli.sio" -o "$work/lrat-streaming-sio" > "$run/logs/r-build-sio.log" 2>&1
rc=$?; record_rc "$rc"; echo "r-build-sio rc=$rc"
{
    echo "r-souc-version=$("$repo/bin/souc" --version 2>&1 | head -1)"
    echo "r-g++=$(g++ --version | head -1)"
    echo "r-cadical-version=$("$cadical" --version 2>&1 | head -1)"
    sha256sum "$cadical"
} | tee "$run/r-tool-versions.txt"

generate_instance() {
    local label="$1"; shift
    local cnf="$work/instances/$label.cnf"
    "$work/instance-generator" "$@" "$cnf" > "$run/logs/r-instance-$label.log" 2>&1
    local rc=$?; record_rc "$rc"
    if [ "$rc" -eq 0 ] && [ -s "$cnf" ]; then
        echo "r-instance label=$label rc=0 $(head -1 "$cnf") sha256=$(sha256sum "$cnf")" | tee -a "$run/r-instances.tsv"
    else
        echo "r-instance label=$label rc=$rc" | tee -a "$run/r-instances.tsv"
    fi
    return "$rc"
}

solve_instance() {
    local label="$1"; local cnf="$2"; local proof="$work/proofs/$label.lrat"
    local time_file="$run/logs/r-solver-$label.time"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$time_file" \
        timeout --signal=TERM --kill-after=30s 2h "$cadical" --lrat=true --no-binary -q "$cnf" "$proof" \
        > "$run/logs/r-solver-$label.log" 2>&1
    local rc=$?
    if [ "$rc" -eq 20 ]; then record_rc 0; else record_rc "$rc"; fi
    local digest=NONE; local bytes=0
    if [ -s "$proof" ]; then digest="$(sha256sum "$proof")"; bytes="$(wc -c < "$proof")"; fi
    echo "r-solver label=$label rc=$rc proof_bytes=$bytes proof_sha256=$digest $(cat "$time_file" 2>/dev/null)" | tee -a "$run/r-solvers.tsv"
    if [ "$rc" -eq 20 ] && [ -s "$proof" ]; then
        printf '%s\t%s\t%s\n' "$label" "$cnf" "$proof" >> "$work/valid-proofs.tsv"
        return 0
    fi
    return 1
}

check_instance() {
    local label="$1"; local cnf="$2"; local proof="$3"
    local twin_out="$run/logs/r-twin-$label.out"; local sio_out="$run/logs/r-sio-$label.out"
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$run/logs/r-twin-$label.time" \
        "$work/lrat-twin" "$cnf" "$proof" > "$twin_out" 2>&1
    local twin_rc=$?
    /usr/bin/time -f 'wall_seconds=%e max_rss_kb=%M' -o "$run/logs/r-sio-$label.time" \
        "$work/lrat-streaming-sio" "$cnf" "$proof" > "$sio_out" 2>&1
    local sio_rc=$?
    echo "r-check label=$label twin_rc=$twin_rc sio_rc=$sio_rc $(grep '^METRIC ' "$twin_out" | tail -1 || true) twin_$(cat "$run/logs/r-twin-$label.time" 2>/dev/null) sio_$(cat "$run/logs/r-sio-$label.time" 2>/dev/null)" | tee -a "$run/r-checks.tsv"
    if [ "$twin_rc" -ne "$sio_rc" ]; then
        cp "$proof" "$run/anomalies/$label-checker-disagreement.lrat"
        { echo "r-anomaly label=$label twin_rc=$twin_rc sio_rc=$sio_rc"; echo "input=$run/anomalies/$label-checker-disagreement.lrat"; cat "$twin_out" "$sio_out"; } >> "$run/r-anomalies.log"
        record_rc 91
    fi
    [ "$twin_rc" -eq 0 ] && [ "$sio_rc" -eq 0 ]
}

run_mutations() {
    local kind="$1"; local count="$2"; local cnf="$3"; local proof="$4"
    local mismatches=0; local seed
    for ((seed = 0; seed < count; ++seed)); do
        local mutation="$work/mutations/$kind-$seed.lrat"
        "$work/lrat-mutate" "$proof" "$mutation" "$seed" >/dev/null 2>&1
        local mrc=$?
        if [ "$mrc" -ne 0 ]; then record_rc 92; continue; fi
        "$work/lrat-twin" "$cnf" "$mutation" > "$work/mutations/$kind-$seed.twin" 2>&1
        local twin_rc=$?
        "$work/lrat-streaming-sio" "$cnf" "$mutation" > "$work/mutations/$kind-$seed.sio" 2>&1
        local sio_rc=$?
        if [ "$twin_rc" -ne "$sio_rc" ]; then
            cp "$mutation" "$run/anomalies/$kind-$seed.lrat"
            { echo "r-anomaly kind=$kind seed=$seed twin_rc=$twin_rc sio_rc=$sio_rc"; echo "input=$run/anomalies/$kind-$seed.lrat"; cat "$work/mutations/$kind-$seed.twin" "$work/mutations/$kind-$seed.sio"; } >> "$run/r-anomalies.log"
            mismatches=$((mismatches + 1)); record_rc 91
        fi
    done
    echo "r-mutations kind=$kind count=$count mismatches=$mismatches" | tee -a "$run/r-mutations.tsv"
    [ "$mismatches" -eq 0 ]
}

for width in 4 8 12 16 24 32; do generate_instance "adder-w$width" adder "$width" || true; done
for rounds in 4 8 16 32 64; do
    for variant in S I1 I2; do generate_instance "sha-r$rounds-$variant" sha "$rounds" "$variant" || true; done
done
: > "$work/valid-proofs.tsv"
for width in 4 8 12 16 24 32; do solve_instance "adder-w$width" "$work/instances/adder-w$width.cnf" || true; done
for rounds in 4 8 16 32 64; do
    for variant in S I1 I2; do solve_instance "sha-r$rounds-$variant" "$work/instances/sha-r$rounds-$variant.cnf" || true; done
done
while IFS=$'\t' read -r label cnf proof; do
    [ -n "$label" ] || continue
    check_instance "$label" "$cnf" "$proof" || true
done < "$work/valid-proofs.tsv"

first_adder="$(awk -F '\t' '$1 ~ /^adder-/ {print; exit}' "$work/valid-proofs.tsv" 2>/dev/null || true)"
first_sha="$(awk -F '\t' '$1 ~ /^sha-/ {print; exit}' "$work/valid-proofs.tsv" 2>/dev/null || true)"
if [ -n "$first_adder" ]; then
    IFS=$'\t' read -r label cnf proof <<< "$first_adder"
    run_mutations adder 1000 "$cnf" "$proof" || true
else
    echo 'r-mutations kind=adder count=1000 skipped=no-valid-proof' | tee -a "$run/r-mutations.tsv"
fi
if [ -n "$first_sha" ]; then
    IFS=$'\t' read -r label cnf proof <<< "$first_sha"
    run_mutations sha 500 "$cnf" "$proof" || true
else
    echo 'r-mutations kind=sha count=500 skipped=no-valid-proof' | tee -a "$run/r-mutations.tsv"
fi

cp "$run/r-job-metadata.txt" "$root/r-$SLURM_JOB_ID-metadata.txt"
cp "$run/r-instances.tsv" "$root/r-$SLURM_JOB_ID-instances.tsv" 2>/dev/null || true
cp "$run/r-solvers.tsv" "$root/r-$SLURM_JOB_ID-solvers.tsv" 2>/dev/null || true
cp "$run/r-checks.tsv" "$root/r-$SLURM_JOB_ID-checks.tsv" 2>/dev/null || true
cp "$run/r-mutations.tsv" "$root/r-$SLURM_JOB_ID-mutations.tsv" 2>/dev/null || true
cp "$run/r-anomalies.log" "$root/r-$SLURM_JOB_ID-anomalies.log" 2>/dev/null || true
echo "r-final-worst_rc=$worst_rc run=$run"
exit "$worst_rc"
