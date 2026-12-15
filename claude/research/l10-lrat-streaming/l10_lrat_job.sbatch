#!/usr/bin/env bash
#SBATCH --job-name=l10-lrat-closing
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/l10-lrat-closing/closing-%j.log
# Model: an LRAT verdict depends only on the CNF and proof bytes; cost is linear
# in total hints H; the compiler version does not change a verdict.
# X1: the Codex Sounio checker and Codex C++23 twin return VERIFIED on all six
# Antigravity instances, proofs reused byte for byte, with H = 1607, 3796, 10501,
# 33933, 173197, 421220 for w = 4, 8, 12, 16, 24, 32.
# X2: all four checkers (Codex .sio, Codex twin, Antigravity .sio, Antigravity
# twin) give the same accept/refuse verdict on at least 1200 seeded mutations of
# those proofs, spread over hint dropped, hint reordered, literal flipped, clause
# id perturbed, truncated, trailing junk. Count REFUTED/MALFORMED splits separately.
# X3: Codex internal check time versus H has log-log slope 1.0 +/- 0.2 for both
# Codex checkers. Use an internal monotonic timer.
# X4: Codex Sounio time is within 30x of the Codex twin at every width.
# X5: both Sounio checkers give the same verdicts when compiled by a Madaros built
# from current origin/main source as with the prebuilt used on 2026-12-07.
# Protocol: per-width median of three serial prebuilt-profile runs including
# parsing through verdict emission. OLS with intercept on six log pairs. X5
# compares exact V/R/M on originals and mutations. Any accept/refuse split is
# an ANOMALY. Preserve all six streams. A timeout is censored, never agreement.
set -Eeuo pipefail
pin=5667f17d3f477db816dfd4b2739b5c7411dc4e06
agy=c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e
main=38414a3a4df7f90e62efc881c06b8ca8bb2c7300
root=/orangefs/training/claude/l10-lrat-closing
export work=/tmp/l10-lrat-closing-$SLURM_JOB_ID out=$root/job-$SLURM_JOB_ID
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
step() { local name=$1; shift; srun -N1 -n1 -c "$SLURM_CPUS_PER_TASK" --mem=0 --chdir="$PWD" --job-name="r-$name" "$@" </dev/null; }
cp -r "$root/bin" "$root/binaries.sha256" .
echo '1687fe6bbf72cc89740c68674a859fb219f61c575290293c4725921984c03b0a  binaries.sha256' | sha256sum -c -
sha256sum -c binaries.sha256
awk 'f{print} /^__CA_BUNDLE__$/{f=1}' "$0" > ca.crt
grep -q 'BEGIN CERTIFICATE' ca.crt
git init -q src
git -C src -c http.sslCAInfo="$work/ca.crt" fetch -q --depth 1 --no-tags https://github.com/Sounio-lang/sounio.git "$pin" "$agy" "$main"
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
checkout main "$main"
step pinned true
input=/orangefs/training/claude/l10-lrat-agy/job-36059
cp "$input"/{artifacts.sha256,miter_w*.cnf,miter_w*.lrat} data/
(cd data; echo '18605fd333d40cf2bcab9fea87e6e4c3bcda10d405ab56ee0015fe6fc7d3cb4b  artifacts.sha256' | sha256sum -c -
 sha256sum -c artifacts.sha256 | tee "$out/inputs.log")
cp -r data "$out/"
D=claude/research/l10-lrat-streaming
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
for suffix in '' _main; do
    compiler=$work/src/bin/madaros-linux-x86_64
    if [[ -n $suffix ]]; then
        compiler=$work/madaros
        export SOUNIO_BUILD_LOCK="$work/build.lock" SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE="$work/cache"
        (cd main; export SOUNIO_STDLIB_PATH="$PWD/stdlib"
         step build-main bash scripts/ci/build_modular_madaros.sh "$compiler" > "$out/build.log" 2>&1)
    fi
    sha256sum "$compiler" | tee -a "$out/compilers.sha256"
    compile src "$compiler" "$D/lrat_streaming_cli.sio" "cs$suffix" > "$out/compile-cs$suffix.log" 2>&1
    compile agy "$compiler" tools/lrat/lrat_stream_check.sio "as$suffix" > "$out/compile-as$suffix.log" 2>&1
    compile agy "$compiler" tests/run-pass/lrat_streaming_checker.sio "test$suffix" > "$out/compile-test$suffix.log" 2>&1
    "bin/test$suffix" | tee "$out/test$suffix.log"
    grep -Fq 'lrat_streaming_checker: PASS' "$out/test$suffix.log"
done
sha256sum bin/* > "$out/checkers.sha256"
step originals bash "src/$D/closing.sh" valid
for width in 4 8 12 16 24 32; do
    step "w$width-$(awk '{print $7 $8 $9 $10 $11 $12}' "$out/miter_w$width-valid.tsv" | paste -sd-)" true
done
step mutations bash "src/$D/closing.sh" mutations
step "$(cut -d' ' -f1-12 "$out/summary" | tr ' ' '-')" true
date -u
exit 0
__CA_BUNDLE__
