#!/usr/bin/env bash
#SBATCH --job-name=c2-slh-dsa-claude
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/c2-slh-dsa/claude/slurm-%j.log
#
# C2 layer 1: SLH-DSA-SHA2-128s signature VERIFICATION in Sounio (Sounio line 9). Lane: claude.
# Branch: wip/c2-slh-dsa-claude. Commit under test: de33d488c0bf49f613f267029fc1d8e5fceb2700
# Verification only: signatures_created=0 anywhere in Sounio. OpenSSL signed the corpus (on t560, beforehand).
#
# ACVP arbiter: usnistgov/ACVP-Server @ c719d09ba78c58c8a2083f0967c23fafb2e088bc (RELEASE/v1.1.0.44),
#   gen-val/json-files/SLH-DSA-sigVer-FIPS205/. SLH-DSA-SHA2-128s cases counted BEFORE the run
#   (internalProjection.json, tgId 19 external/pure + tgId 31 internal; preHash out of scope):
#   14 external pure + 14 internal = 28 test cases (4 valid, 24 invalid).
#
# PREDICTIONS (copied verbatim from docs/audit/C2_SLH_DSA_PREDICTIONS_2026-12-06.md, fixed before any code):
# Model: SLH-DSA verification is a fixed, deterministic computation over SHA-256; a correct implementation agrees with the reference bit for bit, and every bit of the signature is consumed.
# - P2a Sounio verdict == ACVP testPassed for 100% of SHA2-128s pure cases (external and internal), including every case ACVP marks invalid.
# - P2b Sounio, C++23 twin and OpenSSL >= 3.5 agree on >= 200 OpenSSL-generated SHA2-128s signatures over messages of 0..69,632 bytes (OpenSSL signs; Sounio never signs).
# - P2c 100% of single-bit flips of signature, public key or message are rejected by all implementations (all bits of >= 3 signatures; random flips on the rest).
# - P2d wrong signature length (!= 7,856) or public key length (!= 32) is rejected before any hash.
# - P2e one verification ~ 2,100 sha256_compress calls; report the measured count and wall time per verification.
# Anomaly rule: if OpenSSL and the C++23 twin agree with each other but not with ACVP, log it as an anomaly first (possible vector-set issue); never resolve by majority.

set -uo pipefail
COMMIT="de33d488c0bf49f613f267029fc1d8e5fceb2700"
JOB="${SLURM_JOB_ID:-manual}"
OUT="/orangefs/training/claude/c2-slh-dsa/claude"
WORK="/tmp/c2-slh-dsa-claude-$JOB"
ZIG="/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig"
JOBS=$(( ${SLURM_CPUS_PER_TASK:-32} - 2 ))

publish() {
  mkdir -p "$OUT/job-$JOB" 2>/dev/null || true
  cp -rf "$WORK/results" "$WORK/info.txt" "$WORK/build.log" "$OUT/job-$JOB/" 2>/dev/null || true
  mkdir -p "$OUT/job-$JOB/bin" && cp -f "$WORK/cli.elf" "$WORK/twin" "$OUT/job-$JOB/bin/" 2>/dev/null || true
  ( cd "$OUT/job-$JOB" && find . -type f ! -name SHA256SUMS.txt -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS.txt ) 2>/dev/null || true
  true
}
trap publish EXIT
die() { echo "FATAL: $*" >&2; exit 2; }

mkdir -p "$WORK/home" "$WORK/results" "$WORK/tmp" "$WORK/zig-cache" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true
unset SOUC_BIN SOUNIO_SOUC_BIN MADAROS_BIN MADAROS_RAW_BIN SOUNIO_MADAROS_CACHE

{
  echo "node=$(hostname) job=$JOB cpus=$(nproc) date=$(date -u +%Y-%m-%dT%H:%M:%SZ) commit=$COMMIT"
  echo "worker_native_openssl=$(openssl version 2>&1)"
  echo "staged_openssl_runtime=$("$OUT/openssl-runtime/lib/ld-linux-x86-64.so.2" --library-path "$OUT/openssl-runtime/lib" "$OUT/openssl-runtime/openssl" version 2>&1)"
  echo "python=$(python3 --version 2>&1)"
  echo "has_usr_bin_time=$([ -x /usr/bin/time ] && echo 1 || echo 0) has_gxx=$(command -v g++ >/dev/null && echo 1 || echo 0)"
  echo "zig=$($ZIG version 2>&1) zig_sha256=$(sha256sum "$ZIG" | cut -d' ' -f1)"
} > "$WORK/info.txt" 2>&1
cat "$WORK/info.txt"

# 1. source snapshot of the commit under test (git archive of bin stdlib tools/slh_dsa scripts/lib)
TAR="$OUT/src-lean-$COMMIT.tar.gz"
echo "src_tar_sha256=$(sha256sum "$TAR" | cut -d' ' -f1)" | tee -a "$WORK/info.txt"
mkdir -p "$WORK/src" && tar -xzf "$TAR" -C "$WORK/src" || die untar
for f in stdlib/crypto/slh_dsa_sha2_128s.sio stdlib/crypto/sha256.sio tools/slh_dsa/sounio_slh_verify_cli.sio tools/slh_dsa/slh_dsa_twin.cpp tools/slh_dsa/run_c2.py tools/slh_dsa/acvp_to_lines.py; do
  echo "src_sha256 $f $(sha256sum "$WORK/src/$f" | cut -d' ' -f1)" | tee -a "$WORK/info.txt"
done

# 2. build: Sounio CLI (Madaros, committed ELF) and the C++23 twin (zig c++, static)
cd "$WORK/src" || die cd
{
  ./bin/souc --version
  ./bin/souc compile tools/slh_dsa/sounio_slh_verify_cli.sio -o "$WORK/cli.elf"
  echo "souc_rc=$?"
  export ZIG_GLOBAL_CACHE_DIR="$WORK/zig-cache" ZIG_LOCAL_CACHE_DIR="$WORK/zig-cache/local"
  "$ZIG" c++ -target x86_64-linux-musl -std=c++23 -O2 -Wall -Wextra -static tools/slh_dsa/slh_dsa_twin.cpp -o "$WORK/twin"
  echo "zig_rc=$?"
} > "$WORK/build.log" 2>&1
tail -12 "$WORK/build.log"
[[ -x "$WORK/cli.elf" && -x "$WORK/twin" ]] || die "build failed"
echo "cli_elf_sha256=$(sha256sum "$WORK/cli.elf" | cut -d' ' -f1)" | tee -a "$WORK/info.txt"
echo "twin_sha256=$(sha256sum "$WORK/twin" | cut -d' ' -f1)" | tee -a "$WORK/info.txt"
for f in "$OUT"/vectors/acvp/*.json "$OUT"/corpus/*; do echo "input_sha256 $f $(sha256sum "$f" | cut -d' ' -f1)" | tee -a "$WORK/info.txt"; done

# 3. the experiment (parallelism inside this one job)
T0=$(date +%s)
python3 tools/slh_dsa/run_c2.py --work "$WORK" --cli "$WORK/cli.elf" --twin "$WORK/twin" \
  --openssl "$OUT/openssl-runtime/lib/ld-linux-x86-64.so.2 --library-path $OUT/openssl-runtime/lib $OUT/openssl-runtime/openssl" \
  --acvp-dir "$OUT/vectors/acvp" --corpus "$OUT/corpus/openssl_corpus.tsv" --jobs "$JOBS"
RC=$?
echo "run_c2_rc=$RC wall_s=$(( $(date +%s) - T0 ))" | tee -a "$WORK/info.txt"
for f in "$WORK"/results/*; do echo "result_sha256 $(basename "$f") $(sha256sum "$f" | cut -d' ' -f1)" >> "$WORK/info.txt"; done
exit $RC
