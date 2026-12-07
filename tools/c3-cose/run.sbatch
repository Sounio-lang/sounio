#!/usr/bin/env bash
#SBATCH --job-name=c3-cose-claude
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=32
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/c3-cose/claude/slurm-%j.log
#
# C3: COSE_Sign1 with alg -51 (SLH-DSA-SHA2-128s), VERIFY-ONLY. Lane: claude.
# Branch: wip/c3-cose-claude. Submit with: sbatch run.sbatch <commit> (the source
# tarball src-<commit>.tar.gz and its .sha256 must be staged in the output dir).
# draft-ietf-cose-sphincs-plus-11 sha256 993166792b29a8689039efda7fb60024557e8d42080d6f3f5ea949dd4f18d0b9
#
# PREDICTIONS (copied verbatim from the brief, written to PREDICTIONS.md before any code):
# Model: C3 is a pure composition of C1 and C2 on main plus a fixed profile; the verdict is determined by the profile and by C2.
# - P3a >= 200 valid objects (payload 0..~61 KB, object <= 69,632 B) are accepted by the Sounio verifier and by the C++23 twin; OpenSSL verifies the same Sig_structure bytes.
# - P3b every profile mutation is refused by both with 0 SLH-DSA verifier calls: alg != -51 (incl. -7, -52, -48, -49, -50), extra or missing protected keys, crit, non-empty unprotected, nil payload, signature length != 7,856, kid length != 16, kid != SHA-256(pk)[0..16], tag != 18 or nested, array != 4, non-canonical encodings, trailing bytes.
# - P3c 100% of single-bit flips in protected, payload, external_aad and signature are refused by both (all bits for >= 3 objects, random flips on the rest).
# - P3d an otherwise valid object of exactly 69,632 bytes is accepted; 69,633 refused.
# - P3e signatures_created=0 in Sounio; C1 and C2 used unmodified (sha256 equal to main's).
# Anomaly rule: a Sounio/twin disagreement is logged with the full input before deciding who is wrong.

set -uo pipefail
COMMIT="${1:?commit}"
JOB="${SLURM_JOB_ID:?run under Slurm}"
BASE=/orangefs/training/claude/c3-cose/claude
OUT="$BASE/job-$JOB"
WORK="/tmp/c3-cose-claude-$JOB"
ZIG=/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig
RT="$BASE/openssl-runtime"
JOBS=${SLURM_CPUS_PER_TASK:-32}
C1_MAIN=80e571b2676933b80e1212baacaa52b56ef2adcbde67bc18d393edeceb084c2f
C2_MAIN=214f9b5e56bf89d01823f1ece06e40e1f6603e9f0c48e3bf4c49fa3722352ac1
DRAFT_SHA=993166792b29a8689039efda7fb60024557e8d42080d6f3f5ea949dd4f18d0b9

die() { echo "FATAL: $*" >&2; exit 2; }
publish() {
  mkdir -p "$OUT/bin" 2>/dev/null
  cp -f "$WORK"/results/* "$OUT/" 2>/dev/null
  cp -f "$WORK"/bin/* "$OUT/bin/" 2>/dev/null
  ( cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
}
mkdir -p "$WORK"/{home,tmp,src,bin,results,zig-cache,planted} "$OUT" || die mkdir
trap publish EXIT
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache" TMPDIR="$WORK/tmp" LC_ALL=C
export OPENSSL_CONF=/dev/null
unset SOUC_BIN SOUNIO_SOUC_BIN SOUNIO_SOUC_ENGINE MADAROS_BIN MADAROS_RAW_BIN SOUNIO_MADAROS_BIN
ulimit -s unlimited 2>/dev/null || true
info() { echo "$*" | tee -a "$WORK/results/info.txt"; }
T0=$(date +%s)

( cd "$BASE" && sha256sum -c "src-$COMMIT.tar.gz.sha256" ) || die "source tarball hash"
tar -xzf "$BASE/src-$COMMIT.tar.gz" -C "$WORK/src" || die untar
( cd "$BASE" && sha256sum -c openssl-runtime.sha256 > /dev/null ) || die "openssl runtime hash"
OSSL=("$RT/lib/ld-linux-x86-64.so.2" --library-path "$RT/lib" "$RT/openssl")

info "job=$JOB node=$(hostname) partition=$SLURM_JOB_PARTITION qos=${SLURM_JOB_QOS:-?} cpus=$JOBS date=$(date -u +%FT%TZ)"
info "commit=$COMMIT"
info "worker_openssl=$(openssl version 2>&1)"
info "private_openssl=$("${OSSL[@]}" version 2>&1)"
"${OSSL[@]}" version | grep -q '^OpenSSL 3\.5\.9 ' || die "need private OpenSSL 3.5.9"
info "zig=$($ZIG version) zig_sha256=$(sha256sum "$ZIG" | cut -d' ' -f1)"

cd "$WORK/src" || die cd
export SOUNIO_STDLIB_PATH="$WORK/src/stdlib"
c1=$(sha256sum stdlib/crypto/cbor.sio | cut -d' ' -f1)
c2=$(sha256sum stdlib/crypto/slh_dsa_sha2_128s.sio | cut -d' ' -f1)
info "c1_sha256=$c1 main=$C1_MAIN"
info "c2_sha256=$c2 main=$C2_MAIN"
sha256sum stdlib/crypto/{cbor,slh_dsa_sha2_128s,sha256,cose_sign1_slh}.sio tools/c3-cose/* \
  tests/run-pass/cose_sign1_slh_c3.sio bin/souc bin/madaros bin/madaros-linux-x86_64.gz > "$WORK/results/SOURCES.sha256" || die sources

# builds: Sounio with the committed Madaros ELF, twin with zig c++ (static musl)
{
  set -e
  ./bin/souc --version
  ./bin/souc compile tools/c3-cose/cose_verify_cli.sio -o "$WORK/bin/cli.elf"
  ./bin/souc compile tools/c3-cose/c3_harness.sio -o "$WORK/bin/harness.elf"
  ./bin/souc compile tests/run-pass/cose_sign1_slh_c3.sio -o "$WORK/bin/selftest.elf"
  ZIG_GLOBAL_CACHE_DIR="$WORK/zig-cache" ZIG_LOCAL_CACHE_DIR="$WORK/zig-cache/local" \
    "$ZIG" c++ -target x86_64-linux-musl -std=c++23 -O2 -Wall -Wextra -static \
    tools/c3-cose/cose_twin.cpp -o "$WORK/bin/twin"
} > "$WORK/results/build.log" 2>&1
for b in cli.elf harness.elf selftest.elf twin; do [[ -x "$WORK/bin/$b" ]] || die "build of $b failed"; done
"$WORK/bin/selftest.elf" > "$WORK/results/selftest.txt" 2>&1
info "selftest_rc=$? $(tail -1 "$WORK/results/selftest.txt")"

# corpus and differential run
"$WORK/bin/harness.elf" gen "$WORK/corpus" "$WORK/bin/twin" "$JOBS" "${OSSL[@]}" > "$WORK/results/gen.log" 2>&1 || die "gen failed"
info "gen_wall_s=$(( $(date +%s) - T0 ))"
cp "$WORK/corpus"/{gen_summary.txt,expected.tsv,flips_expected.tsv} "$WORK/results/"
( cd "$WORK/corpus" && find cases.*.tsv flips.*.tsv expected.tsv flips_expected.tsv key*.der tbs sig -type f -print0 | sort -z | xargs -0 sha256sum ) > "$WORK/results/CORPUS.sha256"
( cd "$WORK/corpus" && tar -czf "$WORK/results/corpus.tar.gz" cases.*.tsv flips.*.tsv expected.tsv flips_expected.tsv key*.der tbs sig )

"$WORK/bin/harness.elf" run "$WORK/corpus" "$WORK/bin/cli.elf" "$WORK/bin/twin" "$JOBS" > "$WORK/results/run.log" 2>&1
RUN_RC=$?
info "run_rc=$RUN_RC"
cp "$WORK/corpus"/{summary.txt,results.tsv,anomalies.tsv} "$WORK/results/" 2>/dev/null
( cd "$WORK/corpus/out" && find . -type f -print0 | sort -z | xargs -0 cat | sha256sum ) > "$WORK/results/outputs.cat.sha256"
( cd "$WORK/corpus" && tar -czf "$WORK/results/outputs.tar.gz" out )
info "nonempty_stderr_files=$(find "$WORK/corpus/out" -name '*.err' -size +0 | wc -l)"

# the corpus must catch broken verifiers
bash tools/c3-cose/planted-defects.sh "$WORK/src" "$WORK/corpus" "$WORK/planted/m" > "$WORK/results/planted-defects.txt" 2>&1
PLANT_RC=$?
info "planted_defects_rc=$PLANT_RC"

# external anchor: the draft's Appendix B example (no kid, so the profile refuses
# it); OpenSSL verifies its Sig_structure with an empty context string.
{
  echo "$DRAFT_SHA  $BASE/draft/draft-ietf-cose-sphincs-plus-11.txt" | sha256sum -c
  d="$BASE/draft/draft-ietf-cose-sphincs-plus-11.txt"
  s=$(grep -n '/ signature /' "$d" | head -1 | cut -d: -f1)
  e=$(awk -v s="$s" 'NR>s && /\]\)/{print NR; exit}' "$d")
  sig=$(sed -n "$((s+1)),$((e-1))p" "$d" | sed "s/[[:space:]]//g; s/h'//; s/[',\\\\]//g" | grep -E '^[0-9a-f]+$' | tr -d '\n')
  pk=831d26262c95a7290651a7623a26641a5cf8e50105e1683b654aca67cc44756a
  unhex() { printf '%b' "$(printf '%s' "$1" | sed 's/../\\x&/g')"; }
  echo "signature_hex_chars=${#sig}"
  unhex 846a5369676e61747572653144a1013832404466616b65 > "$WORK/appb.tbs"
  unhex "$sig" > "$WORK/appb.sig"
  head -c 18 "$WORK/corpus/key0.der" > "$WORK/appb.der"; unhex "$pk" >> "$WORK/appb.der"
  "${OSSL[@]}" pkeyutl -verify -rawin -pubin -keyform DER -inkey "$WORK/appb.der" -in "$WORK/appb.tbs" -sigfile "$WORK/appb.sig"
  printf 'V\tappb\t%s\t\td28444a1013832a04466616b65591eb0%s\n' "$pk" "$sig" > "$WORK/appb.tsv"
  echo "sounio: $("$WORK/bin/cli.elf" < "$WORK/appb.tsv")"
  echo "twin:   $("$WORK/bin/twin" < "$WORK/appb.tsv")"
} > "$WORK/results/appendix-b.txt" 2>&1

# P3e
ver() { grep "^$1=" "$WORK/results/summary.txt" 2>/dev/null | cut -d= -f2; }
P3E=failed
[[ $c1 == "$C1_MAIN" && $c2 == "$C2_MAIN" ]] && grep -qx 'signatures_created_in_sounio=0' "$WORK/results/gen_summary.txt" && P3E=held
# OpenSSL's half of P3a: every signing job verified over the same bytes
P3A=$(ver P3a)
grep -qx 'openssl_verified_same_bytes=267' "$WORK/results/gen_summary.txt" || P3A=failed
info "wall_s=$(( $(date +%s) - T0 ))"
info "VERDICTS P3a=${P3A:-failed} P3b=$(ver P3b) P3c=$(ver P3c) P3d=$(ver P3d) P3e=$P3E"
[[ $RUN_RC == 0 && $PLANT_RC == 0 ]] || exit 1
