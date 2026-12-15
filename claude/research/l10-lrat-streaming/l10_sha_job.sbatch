#!/usr/bin/env bash
#SBATCH --job-name=l10-sha-miters
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/l10-lrat-closing/sha-%j.log
# Frozen A1 in claude/research/2026-12-07-lrat-streaming-prediction-codex.md
# L7: S/I1 UNSAT for all r in {4,8,16,32,64} within 2 h each, H roughly linear in r.
# L8: S/I2 solver time superlinear in r, r64 unsolved at 2 h (~60% confidence).
# Report largest solved r. L9: internal time/H log-log slopes 1.0 +/- 0.2.
# L10: both checkers agree on every proof and at least 500 seeded mutations.
# C++23 miters compare round states before common fixed-IV feed-forward.
# No extraction from Sounio. A timeout is censored. Preserve every disagreement.
# L9b: the Antigravity pair (as, at) has log-log slope 1.0 +/- 0.2 of internal
# check time versus H; the Codex Sounio checker (cs) exceeds 1.2, because job
# 39491 measured it superlinear from w=24.
# L10b: all four checkers give the same accept/refuse verdict on every completed
# proof and on at least 500 seeded mutations.
# Model: verdicts depend only on the CNF and proof bytes; as, at and ct cost is
# linear in hints H.
set -Eeuo pipefail
pin=5667f17d3f477db816dfd4b2739b5c7411dc4e06
agy=c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e
root=/orangefs/training/claude/l10-lrat-closing
export work=/tmp/l10-sha-$SLURM_JOB_ID out=$root/sha-$SLURM_JOB_ID
mkdir "$work" "$out"
mkdir "$work"/{home,tmp,data} "$out/anomalies"
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
unset SOUC_BIN SOUNIO_SOUC_BIN SOUNIO_MADAROS_BIN MADAROS_RAW_BIN SOUNIO_SOUC_ENGINE
trap 'echo "failure line $LINENO rc=$?"' ERR
trap 'cd /tmp; rm -rf -- "$work"' EXIT
cd "$work"
ulimit -s 1048576
{
    date -u
    echo "$SLURM_JOB_ID $(hostname) $SLURM_JOB_PARTITION ${SLURM_JOB_QOS:-normal}"
    if test -x /usr/bin/time; then echo time=present; else echo time=absent; fi
    df -h /tmp
} | tee "$out/allocation"
rec() { srun -N1 -n1 -c 1 --mem=0 --chdir=/tmp --job-name="r-$1" true </dev/null; }
cp -r "$root/bin" "$root/binaries.sha256" .
echo '1687fe6bbf72cc89740c68674a859fb219f61c575290293c4725921984c03b0a  binaries.sha256' | sha256sum -c -
sha256sum -c binaries.sha256
awk 'f{print} /^__CA_BUNDLE__$/{f=1}' "$0" > ca.crt
grep -q 'BEGIN CERTIFICATE' ca.crt
git init -q src
git -C src -c http.sslCAInfo="$work/ca.crt" fetch -q --depth 1 --no-tags https://github.com/Sounio-lang/sounio.git "$pin" "$agy"
checkout() {
    local dir=$1 rev=$2
    if [[ $dir != src ]]; then
        git init -q "$dir"
        echo "$work/src/.git/objects" > "$dir/.git/objects/info/alternates"
        cp src/.git/shallow "$dir/.git/shallow"
    fi
    git -C "$dir" checkout -q --detach "$rev"
    test "$(git -C "$dir" rev-parse HEAD)" = "$rev"
    echo "$dir $rev" | tee -a "$out/heads"
}
checkout src "$pin"
checkout agy "$agy"
echo "$pin" > "$out/head"
D=claude/research/l10-lrat-streaming
export compare=$work/src/$D/compare.sh checkers='cs ct as at' limit=2h
for arm in src agy; do
    (cd "$arm"; bash scripts/lib/materialize_madaros_prebuilt.sh
     echo 'b1f4d8f038624c5276eedc249297c316533fe535950ef488df60a1fecbfda870  bin/madaros-linux-x86_64' | sha256sum -c -)
done
compile() (
    cd "$work/$1"
    export MADAROS_RAW_BIN=$2 SOUNIO_STDLIB_PATH=$PWD/stdlib
    ./bin/souc info
    ./bin/souc check "$3" --science-boundary off
    ./bin/souc compile "$3" -o "$work/bin/$4" --science-boundary off
    test -x "$work/bin/$4"
)
compiler=$work/src/bin/madaros-linux-x86_64
sha256sum "$compiler" src/claude/research/2026-12-07-lrat-streaming-prediction-codex.md > "$out/compilers.sha256"
compile src "$compiler" "$D/lrat_streaming_cli.sio" cs > "$out/compile-cs.log" 2>&1
compile agy "$compiler" tools/lrat/lrat_stream_check.sio as > "$out/compile-as.log" 2>&1
cat "$out/compilers.sha256" "$out/compile-cs.log" "$out/compile-as.log" > "$out/compile.log"
sha256sum bin/* > "$out/tools.sha256"
rec pinned
solve() {
    local label=r$1-$2 rc=0 status size=0
    local cnf=data/$label.cnf proof=data/$label.lrat
    bin/generator sha "$1" "$2" "$cnf"
    cp "$cnf" "$out/"
    sha256sum "$cnf" > "$out/$label.sha256"
    (
        ulimit -f 12582912
        exec bin/usage "$label" "$out/$label.usage" --stdout "$out/$label.solver" --stderr "$out/$label.err" -- \
            timeout -k 15s 2h bin/cadical --lrat=true --binary=false "$cnf" "$proof"
    ) || rc=$?
    if [[ -f $proof ]]; then size=$(stat -c '%s' "$proof"); fi
    case $rc in
        20)
            if ((size >= 12884901888)); then
                rm -f "$proof"
                status=CENSORED-DISK
            else
                test -s "$proof"
                grep -q '^s UNSATISFIABLE' "$out/$label.solver"
                status=UNSAT
            fi
            ;;
        10) rm -f "$proof"; status=SAT;;
        124|137) rm -f "$proof"; status=CENSORED;;
        153) rm -f "$proof"; status=CENSORED-DISK;;
        *) rm -f "$proof"; status=ERROR;;
    esac
    echo "$label $status $rc $size" | tee "$out/$label.status"
    if [[ $status == UNSAT ]]; then
        sha256sum "$proof" >> "$out/$label.sha256"
        gzip -1c "$proof" > "$out/$label.lrat.gz"
        bash "$compare" "$label" 6 1 0
    else
        rm -f "$proof"
    fi
}
export -f solve
# Ten independent solves in one allocation, each with its own two-hour clock.
for r in 4 8 16 32 64; do
    for v in I1 I2; do echo "$r $v"; done
done | xargs -n2 -P10 bash -euo pipefail -c 'solve "$@"' _
cat "$out"/*.status | sort -V | tee "$out/solves"
for v in I1 I2; do
    largest=$(awk -v v="-$v" '$1~v && $2=="UNSAT"{print $1}' "$out/solves" | tail -1)
    rec "$v-largest-${largest:-none}"
done
shopt -s nullglob
proofs=(data/*.lrat)
if ((${#proofs[@]})); then
    # As in the original plan, mutate one completed SHA proof. Use the smallest.
    first=$(stat -c '%s %n' "${proofs[@]}" | sort -n | awk 'NR==1 {print $2}')
    label=$(basename "$first" .lrat)
    for kind in {0..5}; do echo "$label $kind 84 9000000"; done |
        xargs -P6 -n4 bash "$compare"
    cat "$out"/r*-*.tsv > "$out/rows.tsv"
    awk '$2!="valid"{n++;s[$5]++} END{print n,s["AGREE"]+0,s["ANOMALY"]+0,s["CENSORED"]+0,s["ERROR"]+0}' "$out/rows.tsv" | tee "$out/mutations"
    rec "mutations-$(tr ' ' '-' < "$out/mutations")"
    for f in "$out"/r*-valid-6/{cs,ct,as,at}.out; do echo "$f"; cat "$f"; done > "$out/times"
else
    rec no-completed-proofs
fi
(cd "$out"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
if grep -q ' ERROR ' "$out/solves"; then exit 1; fi
date -u
exit 0
__CA_BUNDLE__
