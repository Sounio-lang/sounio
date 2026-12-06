#!/bin/bash
#SBATCH --job-name=c1-harness-port
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/c1-codex/harness-port/slurm-%j.log
#
# Predictions (recorded before code):
# H1: Sounio harness (tools/c1-cbor/harness.sio, Madaros) and C++23 harness twin
#     (tools/c1-cbor/harness_twin.cpp, GCC 14.2.0 static), run on the A2 inputs
#     (corpus sha256 ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a,
#     the four executables of job 34804), produce byte-identical per-case results files.
# H2: Both equal the Perl run's run-34804/results.tsv
#     (sha256 bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5)
#     byte for byte: same format, same row order. Expected counts: 2,063 distinct
#     strict inputs, 895 accepted byte-exact by all four, 1,168 refused by all four,
#     0 disagreements; 444/444 protocol fields; 31/31 Sig_structure triples
#     (and two-way compare equals 0d121cbcaf0e6f1ccb48ba92e036c0148001a81287be2e2c970868a477cfd2e1).
# H3: Sounio corpus generator (tools/c1-cbor/corpus.sio) reproduces the A2 corpus
#     (sha256 ece92aba5788b141a0ff83eb6d23f4d04de16cc7df7081e3ca594398482fdf2a)
#     byte for byte.
# Anomaly rule: Any mismatch is logged with complete input, both harness outputs,
#     and the Perl baseline output before adjudication.
set -euo pipefail
share=/orangefs/training/claude/c1-codex/harness-port
run="$share/run-$SLURM_JOB_ID"
mkdir -p "$run/sio" "$run/cpp" "$run/sio-two-way" "$run/cpp-two-way"
work=$(mktemp -d /tmp/c1-harness-port.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
df -PT .
hostname
ulimit -c 0
ulimit -s
tar -xf "$share/stage.tar"
sha256sum --check --quiet inputs.sha256

export SOUNIO_SOUC_ENGINE=madaros SOUNIO_REQUIRE_COMMITTED_MADAROS=1
./bin/souc check tools/c1-cbor/corpus.sio > "$run/corpus-check.log" 2>&1
./bin/souc check tools/c1-cbor/harness.sio > "$run/harness-check.log" 2>&1
./bin/souc compile tools/c1-cbor/corpus.sio -o ./corpus-sio > "$run/corpus-compile.log" 2>&1
./bin/souc compile tools/c1-cbor/harness.sio -o ./harness-sio > "$run/harness-compile.log" 2>&1
grep -F 'Madaros v' "$run/corpus-compile.log"
grep -F 'Madaros v' "$run/harness-compile.log"
sha256sum bin/madaros-linux-x86_64
cp corpus-sio harness-sio harness-cpp "$run/"

# H3: corpus generation
./corpus-sio protocol > "$run/corpus-sio.tsv"
./harness-cpp corpus protocol > "$run/corpus-cpp.tsv"
cmp -s "$run/corpus-sio.tsv" codex.tsv
cmp -s "$run/corpus-cpp.tsv" codex.tsv
sha256sum "$run/corpus-sio.tsv" "$run/corpus-cpp.tsv" codex.tsv

# H1 & H2: four-way cross-check
./harness-sio cross-check "$run/sio"
./harness-cpp cross-check "$run/cpp"

# Log complete anomalies before deciding who is wrong if any mismatch occurs
./harness-sio reconcile "$run/sio/results.tsv" "$run/cpp/results.tsv" perl-run-34804-results.tsv "$run/reconcile-anomalies.tsv"
./harness-cpp reconcile "$run/sio/results.tsv" "$run/cpp/results.tsv" perl-run-34804-results.tsv "$run/reconcile-anomalies-cpp.tsv"
cmp -s "$run/sio/summary.tsv" "$run/cpp/summary.tsv"
cmp -s "$run/sio/summary.tsv" perl-run-34804-summary.tsv
cmp -s "$run/sio/anomalies.tsv" "$run/cpp/anomalies.tsv"
cmp -s "$run/sio/anomalies.tsv" perl-run-34804-anomalies.tsv

./harness-sio audit "$run/sio" pre-a2-results.tsv | tee "$run/sio/prediction-audit.txt"
./harness-cpp audit "$run/cpp" pre-a2-results.tsv | tee "$run/cpp/prediction-audit.txt"
cmp -s "$run/sio/prediction-audit.txt" "$run/cpp/prediction-audit.txt"
cmp -s "$run/sio/prediction-audit.txt" perl-run-34804-prediction-audit.txt

# Two-way compare
./harness-sio compare codex.tsv ./build/codex-sio ./build/codex-cpp "$run/sio-two-way" | tee "$run/sio-two-way/counts.txt"
./harness-cpp compare codex.tsv ./build/codex-sio ./build/codex-cpp "$run/cpp-two-way" | tee "$run/cpp-two-way/counts.txt"
cmp -s "$run/sio-two-way/results.tsv" "$run/cpp-two-way/results.tsv"
cmp -s "$run/sio-two-way/results.tsv" perl-run-34804-two-way-results.tsv
cmp -s "$run/sio-two-way/counts.txt" "$run/cpp-two-way/counts.txt"
cmp -s "$run/sio-two-way/counts.txt" perl-run-34804-two-way-counts.txt
cmp -s "$run/sio-two-way/disagreements.tsv" "$run/cpp-two-way/disagreements.tsv"
cmp -s "$run/sio-two-way/disagreements.tsv" perl-run-34804-two-way-disagreements.tsv

sha256sum "$run/sio/results.tsv" "$run/cpp/results.tsv" perl-run-34804-results.tsv "$run/sio-two-way/results.tsv" "$run/cpp-two-way/results.tsv" perl-run-34804-two-way-results.tsv
echo "H1=PASS H2=PASS H3=PASS"
