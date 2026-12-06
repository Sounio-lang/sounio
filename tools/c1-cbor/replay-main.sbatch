#!/bin/bash
#SBATCH --job-name=c1-main-replay
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:25:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/c1-codex/integrated-replay/slurm-%j.log
#
# Prediction (recorded before submission):
# R1: Both harnesses (tools/c1-cbor/harness.sio compiled by Madaros, and
#     tools/c1-cbor/harness_twin.cpp compiled statically with GCC 14.2.0)
#     produce byte-identical results.tsv files on the A2 corpus using
#     job-34804 codex-sio + codex-cpp and 0b5b0aa9-built agy-sio + agy-cpp.
# R2: Both results.tsv files equal job 35572's results.tsv
#     (sha256 bdc6a7b9a730007c1f76176f503df61749a8fe0d0a037fb9fc3341428ca8f1b5)
#     byte for byte: 2,063 distinct strict inputs, 895 accepted by all four,
#     1,168 refused by all four, 0 disagreements, 444/444 protocol fields,
#     and 31/31 Sig_structure triples.
set -euo pipefail
share=/orangefs/training/claude/c1-codex/integrated-replay
run="$share/run-$SLURM_JOB_ID"
mkdir -p "$run/sio" "$run/cpp"
work=$(mktemp -d /tmp/c1-main-replay.XXXXXXXX)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
df -PT .
hostname
ulimit -c 0
ulimit -s
tar -xf "$share/stage.tar"
sha256sum --check --quiet inputs.sha256
cat MAIN_HEAD.txt

(
  cd main-0b5b0aa9
  unset SOUNIO_STDLIB_PATH
  export SOUNIO_SOUC_ENGINE=madaros SOUNIO_REQUIRE_COMMITTED_MADAROS=1
  ./bin/souc check tools/cbor_c1/sounio_cbor_cli.sio > "$run/agy-sio-check.log" 2>&1
  ./bin/souc compile tools/cbor_c1/sounio_cbor_cli.sio -o ../build/agy-sio > "$run/agy-sio-compile.log" 2>&1
  grep -F 'Madaros v' "$run/agy-sio-compile.log"
  sha256sum bin/madaros-linux-x86_64
)

(
  cd codex-harness
  unset SOUNIO_STDLIB_PATH
  export SOUNIO_SOUC_ENGINE=madaros SOUNIO_REQUIRE_COMMITTED_MADAROS=1
  ./bin/souc check tools/c1-cbor/harness.sio > "$run/harness-check.log" 2>&1
  ./bin/souc compile tools/c1-cbor/harness.sio -o ../harness-sio > "$run/harness-compile.log" 2>&1
  grep -F 'Madaros v' "$run/harness-compile.log"
  sha256sum bin/madaros-linux-x86_64
)

cp build/agy-sio build/agy-cpp harness-sio harness-cpp "$run/"
sha256sum build/codex-sio build/codex-cpp build/agy-sio build/agy-cpp harness-sio harness-cpp

./harness-sio cross-check "$run/sio"
./harness-cpp cross-check "$run/cpp"

./harness-sio reconcile "$run/sio/results.tsv" "$run/cpp/results.tsv" results-35572.tsv "$run/reconcile-anomalies.tsv"
./harness-cpp reconcile "$run/sio/results.tsv" "$run/cpp/results.tsv" results-35572.tsv "$run/reconcile-anomalies-cpp.tsv"

cmp -s "$run/sio/results.tsv" "$run/cpp/results.tsv"
cmp -s "$run/sio/results.tsv" results-35572.tsv
cmp -s "$run/sio/summary.tsv" summary-35572.tsv
cmp -s "$run/cpp/summary.tsv" summary-35572.tsv
cmp -s "$run/sio/anomalies.tsv" anomalies-35572.tsv
cmp -s "$run/cpp/anomalies.tsv" anomalies-35572.tsv

./harness-sio audit "$run/sio" pre-a2-results.tsv | tee "$run/sio/prediction-audit.txt"
./harness-cpp audit "$run/cpp" pre-a2-results.tsv | tee "$run/cpp/prediction-audit.txt"
cmp -s "$run/sio/prediction-audit.txt" "$run/cpp/prediction-audit.txt"
cmp -s "$run/sio/prediction-audit.txt" prediction-audit-35572.txt

cat "$run/sio/summary.tsv"
sha256sum "$run/sio/results.tsv" "$run/cpp/results.tsv" results-35572.tsv
echo "R1=PASS R2=PASS"
