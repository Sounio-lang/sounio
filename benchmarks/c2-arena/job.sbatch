#!/usr/bin/env bash
#SBATCH --job-name=c2arena-codex
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/c2arena-codex-%j.log
#
# Models: M_reclaim (ADR-010 regions reclaim every sha256_compress frame and loop iteration; growth bounded) vs M_leak (#2820 comment in stdlib/crypto/sha256.sio still holds: ~1.1-1.3 KiB per call never reclaimed).
# PA1: MaxRSS(N=4e6)-MaxRSS(N=1e4) < 64 MiB for arm A (<16 B/call). Under M_leak ~4.4-5.2 GB.
# PA2: same bound for arm B.
# PA3: arm C MaxRSS(K=1000)-MaxRSS(K=10) < 64 MiB.
# PA4: every printed digest equals the C++23 twin bit for bit.
# Anomaly: slope between 16 B and 1 KiB/call = partial reclamation; log and classify, do not explain away.
set -euo pipefail
SHA=a89178f00484458097b0a83c4cc44c4bb59f4f43
WORK=/tmp/c2arena-codex-$SLURM_JOB_ID
OUT=/orangefs/training/claude/c2-arena-slope/codex
mkdir -p "$WORK/home" "$OUT"
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
awk 'f {print} /^__CA_BUNDLE__$/ {f=1}' "$0" > "$WORK/ca.crt"
grep -q 'BEGIN CERTIFICATE' "$WORK/ca.crt" || cp /etc/ssl/certs/ca-certificates.crt "$WORK/ca.crt"
exec > >(tee "$OUT/job.log") 2>&1
trap 'rc=$?; echo "$rc" > "$OUT/job-exit.txt"; exit "$rc"' EXIT
date -u; hostname; echo "job=$SLURM_JOB_ID commit=$SHA"
git init -q "$WORK/src"
git -C "$WORK/src" -c http.sslCAInfo="$WORK/ca.crt" fetch --depth 1 --no-tags https://github.com/Sounio-lang/sounio.git "$SHA"
git -C "$WORK/src" checkout -q --detach FETCH_HEAD
test "$(git -C "$WORK/src" rev-parse HEAD)" = "$SHA"
cd "$WORK/src"
bash scripts/lib/materialize_madaros_prebuilt.sh
export SOUNIO_SOUC_ENGINE=madaros
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
./bin/souc --version
sha256sum bin/souc bin/madaros bin/madaros-linux-x86_64 stdlib/crypto/sha256.sio benchmarks/c2-arena/* > "$OUT/hashes.txt"
ZIG=/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig
"$ZIG" version
sha256sum "$ZIG" >> "$OUT/hashes.txt"
"$ZIG" c++ -std=c++23 -O2 benchmarks/c2-arena/twin.cpp -o "$WORK/twin"
sha256sum "$WORK/twin" >> "$OUT/hashes.txt"
printf 'arm\tcount\tcheck_rc\tcompile_rc\trun_rc\ttwin_rc\n' > "$OUT/status.tsv"
for arm in a b c; do
    counts='10000 100000 1000000 4000000'
    [ "$arm" != c ] || counts='10 100 1000'
    for n in $counts; do
        tag=$arm-$n
        source="$WORK/$tag.sio"
        binary="$WORK/$tag"
        sed -E "s/(let [nk]: i64 = )[0-9]+/\1$n/" "benchmarks/c2-arena/$arm.sio" > "$source"
        cp "$source" "$OUT/"
        sha256sum "$source" >> "$OUT/hashes.txt"
        ck=0; cc=0; rr=NA; tr=0
        ./bin/souc check "$source" > "$OUT/$tag.check.log" 2>&1 || ck=$?
        ./bin/souc compile "$source" -o "$binary" > "$OUT/$tag.compile.log" 2>&1 || cc=$?
        if [[ $cc == 0 && -x "$binary" ]]; then
            sha256sum "$binary" >> "$OUT/hashes.txt"
            rr=0
            if [[ -x /usr/bin/time ]]; then
                srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-c2arena-$tag" /usr/bin/time -v -o "$OUT/$tag.time" "$binary" > "$OUT/$tag.sounio" 2> "$OUT/$tag.stderr" || rr=$?
            else
                srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-c2arena-$tag" "$binary" > "$OUT/$tag.sounio" 2> "$OUT/$tag.stderr" || rr=$?
            fi
        fi
        "$WORK/twin" "$arm" "$n" > "$OUT/$tag.twin" 2> "$OUT/$tag.twin.stderr" || tr=$?
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$arm" "$n" "$ck" "$cc" "$rr" "$tr" >> "$OUT/status.tsv"
    done
done
date -u
exit 0
__CA_BUNDLE__
