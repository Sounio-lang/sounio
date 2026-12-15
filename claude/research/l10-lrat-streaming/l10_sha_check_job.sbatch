#!/usr/bin/env bash
#SBATCH --job-name=l10-sha-check
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/l10-lrat-closing/sha-check-%j.log
# Saved-proof SHA-256 miter verification using only the three fast checkers:
# checkers='ct as at'. No cs in this job: job 39535 runs 'cs ct as at' serially
# per proof, and superlinear cs spent over 4 minutes on the smallest proof
# (r4-I1), blocking ct, as and at behind it; job 39535 stays running for cs.
# Model: verdicts depend only on the bytes; cost is linear in H.
# Predictions: all three (ct, as, at) accept (VERIFIED) every proof; all three
# give the same accept/refuse verdict on 504 seeded mutations of r4-I1; as and
# at have log-log slope 1.0 +/- 0.2 of internal check time versus H.
set -Eeuo pipefail
labels='r4-I1 r4-I2 r8-I1 r8-I2 r16-I1'
pin=5667f17d3f477db816dfd4b2739b5c7411dc4e06
agy=c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e
root=/orangefs/training/claude/l10-lrat-closing
export saved=$root/sha-39535
export work=/tmp/l10-sha-check-$SLURM_JOB_ID out=$root/sha-check-$SLURM_JOB_ID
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
    echo "labels=$labels"
    if test -x /usr/bin/time; then echo time=present; else echo time=absent; fi
    df -h /tmp
} | tee "$out/allocation"
echo "$labels" > "$out/labels"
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
D=claude/research/l10-lrat-streaming
export compare=$work/src/$D/compare.sh checkers='ct as at' limit=2h
(
    cd agy
    bash scripts/lib/materialize_madaros_prebuilt.sh
    echo 'b1f4d8f038624c5276eedc249297c316533fe535950ef488df60a1fecbfda870  bin/madaros-linux-x86_64' | sha256sum -c -
)
compile() (
    cd "$work/$1"
    export MADAROS_RAW_BIN=$2 SOUNIO_STDLIB_PATH=$PWD/stdlib
    ./bin/souc info
    ./bin/souc check "$3" --science-boundary off
    ./bin/souc compile "$3" -o "$work/bin/$4" --science-boundary off
    test -x "$work/bin/$4"
)
compiler=$work/agy/bin/madaros-linux-x86_64
sha256sum "$compiler" > "$out/compilers.sha256"
compile agy "$compiler" tools/lrat/lrat_stream_check.sio as > "$out/compile-as.log" 2>&1
sha256sum bin/* > "$out/tools.sha256"
rec pinned
check_one() {
    local label=$1
    cp "$saved/$label.cnf" "data/$label.cnf"
    cp "$saved/$label.lrat.gz" "data/$label.lrat.gz"
    gzip -dc "data/$label.lrat.gz" > "data/$label.lrat"
    rm -f "data/$label.lrat.gz"
    grep -Fq "  data/$label.lrat" "$saved/$label.sha256"
    sha256sum -c "$saved/$label.sha256" > "$out/$label.verify"
    awk '$2!="d" && $1!="c" {for(i=2;i<NF;i++) if($i==0){h+=NF-i-1;break}} END{print FILENAME,h}' "data/$label.lrat" > "$out/$label.hints"
    bash "$compare" "$label" 6 1 0
}
export -f check_one
printf '%s\n' $labels | xargs -n1 -P "$SLURM_CPUS_PER_TASK" bash -euo pipefail -c 'check_one "$@"' _
: > "$out/hints"
for label in $labels; do
    cat "$out/$label.hints" >> "$out/hints"
    rec "$label-$(awk '{print $5 "-" $7 $8 $9}' "$out/$label-valid.tsv")"
done
if [[ " $labels " == *" r4-I1 "* ]]; then
    for kind in {0..5}; do echo "r4-I1 $kind 84 9000000"; done |
        xargs -P6 -n4 bash "$compare"
fi
shopt -s nullglob
cat "$out"/r*-*.tsv > "$out/rows.tsv"
if [[ " $labels " == *" r4-I1 "* ]]; then
    awk '$2!="valid"{n++;s[$5]++} END{print n,s["AGREE"]+0,s["ANOMALY"]+0,s["CENSORED"]+0,s["ERROR"]+0}' "$out/rows.tsv" | tee "$out/mutations"
    rec "mutations-$(tr ' ' '-' < "$out/mutations")"
fi
for f in "$out"/r*-valid-6/{ct,as,at}.out; do echo "$f"; cat "$f"; done > "$out/times"
(cd "$out"; find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
awk '$5=="ERROR"{exit 1}' "$out/rows.tsv"
date -u
exit 0
__CA_BUNDLE__
