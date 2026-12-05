#!/usr/bin/env bash
# scripts/silicon/kir0_divsqrt_ioctl.sh -- dense silicon sweep of det.div / det.sqrt as kir0_sass
# lowers them (integer digit recurrence, no MUFU / FCHK / vendor subroutine), launched with no
# NVIDIA userspace by tests/oracles/sass/nv_ioctl_divsqrt.cpp and compared bit for bit with x86
# divss / sqrtss under FTZ|DAZ (NaN canonicalised to 0x7FC00000).
#
# Usage (on a host with the repository at <commit>):
#   kir0_divsqrt_ioctl.sh <commit> <sm> <gres> > job.sbatch
#   sm 75 = Quadro RTX 8000 (gres gpu:quadro_rtx_8000:1), sm 89 = L4 (gres gpu:l4:1)
#   kir0_divsqrt_ioctl.sh --selftest   (the job's summary check, on synthetic summaries)
# Self-contained job: words and runner travel base64-encoded after a marker line (nothing may
# follow the payload), sha256 of each in the header. The node needs only the kernel modules.
set -euo pipefail

# The summary check that ends the job: every phase present with its element count, zero div and
# sqrt mismatches, zero untouched outputs, libcuda not mapped, runner exit 0. Kept in one function
# so --selftest runs the exact text the job runs.
summary_tail() {
cat <<'TAIL'
want_phase() {  # name elems
  local l; l=$(grep "^phase $1 " summary.txt || true)
  [[ -n "$l" ]] || { rec "r-pred-phase-$1-missing-failed"; ok=0; return; }
  local e dm sm ut
  e=$(sed -n 's/.* elems \([0-9]*\).*/\1/p' <<<"$l"); dm=$(sed -n 's/.* div_mismatch \([0-9]*\).*/\1/p' <<<"$l")
  sm=$(sed -n 's/.* sqrt_mismatch \([0-9]*\).*/\1/p' <<<"$l"); ut=$(sed -n 's/.* untouched \([0-9]*\).*/\1/p' <<<"$l")
  if [[ "$e" == "$2" && "$dm" == 0 && "$sm" == 0 && "$ut" == 0 ]]; then rec "r-pred-phase-$1-held"
  else rec "r-pred-phase-$1-e$e-d$dm-s$sm-u$ut-failed"; ok=0; fi
}
want_phase S 4294967296
want_phase R 4294967296
want_phase X 4294967296
want_phase B 1073741824
grep -q ' libcuda_mapped 0$' summary.txt && rec "r-pred-libcuda0-held" || { rec "r-pred-libcuda-failed"; ok=0; }
[[ "$rc" == 0 ]] || ok=0
rec "r-done-ok$ok"
[[ $ok -eq 1 ]] && exit 0
exit 1
TAIL
}

if [[ "${1:-}" == --selftest ]]; then
  T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
  good='phase S elems 4294967296 div_mismatch 0 sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
phase R elems 4294967296 div_mismatch 0 sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
phase X elems 4294967296 div_mismatch 0 sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
phase B elems 1073741824 div_mismatch 0 sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
total chunks 832 bad 0 wall 1.0 libcuda_mapped 0'
  run_tail() {  # summary text, runner rc -> exit status of the tail
    printf '%s\n' "$1" > "$T/summary.txt"
    ( cd "$T" && bash -c "rec() { :; }; ok=1; rc=$2
$(summary_tail)" ) >/dev/null 2>&1
  }
  st=0
  run_tail "$good" 0 || { echo "selftest FAILED: a clean summary was refused" >&2; st=1; }
  run_tail "${good/div_mismatch 0 sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
phase B/div_mismatch 1 sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
phase B}" 0 && { echo "selftest FAILED: a div mismatch was accepted" >&2; st=1; }
  run_tail "${good/sqrt_mismatch 0 untouched 0 hash_div 1 hash_sqrt 2
phase R/sqrt_mismatch 3 untouched 0 hash_div 1 hash_sqrt 2
phase R}" 0 && { echo "selftest FAILED: a sqrt mismatch was accepted" >&2; st=1; }
  run_tail "$(grep -v '^phase X' <<<"$good")" 0 && { echo "selftest FAILED: a missing phase was accepted" >&2; st=1; }
  run_tail "${good/libcuda_mapped 0/libcuda_mapped 1}" 0 && { echo "selftest FAILED: libcuda mapped was accepted" >&2; st=1; }
  run_tail "$good" 5 && { echo "selftest FAILED: a nonzero runner exit was accepted" >&2; st=1; }
  run_tail "${good/elems 1073741824/elems 16777216}" 0 && { echo "selftest FAILED: a short phase was accepted" >&2; st=1; }
  [[ $st -eq 0 ]] && echo "kir0_divsqrt_ioctl selftest passed (1 accepted, 6 refused)."
  exit $st
fi

COMMIT="${1:?commit}"
SM="${2:?sm}"
GRES="${3:?gres}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
[[ -z "$(git -C "$ROOT" status --porcelain -- self-hosted/gpu tests/oracles scripts/silicon)" ]] || fail "dirty tree"
case "$SM" in 75|89) ;; *) fail "sm must be 75 or 89" ;; esac
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
O="$ROOT/tests/oracles/sass"
for s in kir/kir0_sass sass_encode; do
  SOUNIO_SOUC_ENGINE=madaros "$ROOT/bin/souc" compile "$ROOT/self-hosted/gpu/$s.sio" -o "$W/${s##*/}" >"$W/souc.log" 2>&1 \
    || { tail -20 "$W/souc.log" >&2; fail "Madaros: $s.sio"; }
  grep -q '^Madaros v' "$W/souc.log" || fail "$s.sio not compiled by Madaros"
  chmod +x "$W/${s##*/}"
done
mkdir "$W/p"
"$W/kir0_sass" --divsqrt "$SM" >"$W/prog.tsv" || fail "kir0_sass --divsqrt refused"
cmp -s "$W/prog.tsv" "$O/divsqrt_sm$SM.tsv" || fail "program differs from the committed golden"
"$W/sass_encode" "$W/prog.tsv" >"$W/words.txt" || fail "encoder refused the program"
cmp -s "$W/words.txt" "$O/divsqrt_sm$SM.words" || fail "words differ from the committed golden"
cp "$W/words.txt" "$W/p/words.txt"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc -o "$W/p/nv_ioctl_divsqrt" \
  "$O/nv_ioctl_divsqrt.cpp"
# the nodes run glibc 2.39: refuse a runner that needs newer symbols
MAXG="$(objdump -T "$W/p/nv_ioctl_divsqrt" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)"
[[ "$(printf '%s\n2.39\n' "$MAXG" | sort -V | tail -1)" == 2.39 ]] || fail "runner needs GLIBC_$MAXG"
strip "$W/p/nv_ioctl_divsqrt"
S_W="$(sha256sum "$W/words.txt" | cut -c1-64)"
S_R="$(sha256sum "$W/p/nv_ioctl_divsqrt" | cut -c1-64)"

cat <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=kir0-divsqrt-ioctl-sm$SM
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --gres=$GRES
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --time=00:45:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/kir0-divsqrt-ioctl-%j.log
#
# det.div / det.sqrt sweep with NO NVIDIA userspace: the integer-recurrence routines of
# self-hosted/gpu/kir/kir0_sass.sio (emit_div / emit_sqrt, the sequences the rmsnorm kernel
# runs), lowered by \`kir0_sass --divsqrt $SM\` and encoded by sass_encode.sio (both Madaros),
# launched by nv_ioctl_divsqrt (C++23, ioctl on /dev/nvidiactl and /dev/nvidia-uvm; no libcuda,
# no ptxas, no CUDA toolkit; only the open kernel module 595.71.05 is NVIDIA's). Commit $COMMIT, sm_$SM.
# Payload sha256: words.txt $S_W (== tests/oracles/sass/divsqrt_sm$SM.words, Madaros output)
#                 nv_ioctl_divsqrt $S_R
#
# PREDICTION (written before submission, 2026-12-04): 0 mismatches against x86 divss / sqrtss
# (MXCSR FTZ|DAZ, round to nearest even, NaN -> 0x7FC00000), 0 untouched outputs, libcuda not mapped:
#   S  2^32 elements: a = every bit pattern (sqrt exhaustive), b = rotl(a,13) ^ 0x5bd1e995
#   R  2^32 elements: a = 1.0, b = every bit pattern (reciprocal exhaustive)
#   X  2^32 elements: random pairs (splitmix64), all classes of input
#   B  2^30 elements: normal pairs with the quotient exponent at the FTZ and overflow edges
# Model: the routines are Det/Binary32DivSqrt.lean div / sqrt (afterRounding) unrolled; the
# Lean definitions are proved to round to nearest-even across binades (Binary32DivSqrtNearest,
# PR "binary32 div and sqrt nearest across binades") and were measured equal to sqrtss on all
# 2^32 inputs and to divss on 3M pairs; x86 SSE detects tininess after rounding, as afterRounding
# does. The words equal the ones the rmsnorm jobs 34133/34135/34144/34145 executed correctly.
# Risks named in advance: a lane-dependent difference the rmsnorm cases never reached (they divide
# by a lane-uniform value), a stale cache line between chunks (inputs and outputs are reused
# buffers, refilled each chunk), the 10 s launch timeout, the GPFIFO ring (832 + 1 entries < 1024).
#
# Results as Slurm step names: r-node-*, r-rc*, r-phase-*, r-pred-*, r-done.
set -uo pipefail
SELF="\$0"
JOB="\${SLURM_JOB_ID:-manual}"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="\$1" true < /dev/null > /dev/null 2>&1 || true; }
die() { rec "r-abort-\$(echo "\$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)"; exit 2; }
WORK="\$(mktemp -d "/tmp/kir0-divsqrt-ioctl-\$JOB.XXXXXXXX")" && cd "\$WORK" || die mktemp
rec "r-node-\$(hostname | cut -c1-30)"
awk 'f { print } /^__PAYLOAD__\$/ { f = 1 }' "\$SELF" | base64 -d | tar -xz || die payload
[[ "\$(sha256sum words.txt | cut -c1-64)" == "$S_W" ]] || die sha-words
[[ "\$(sha256sum nv_ioctl_divsqrt | cut -c1-64)" == "$S_R" ]] || die sha-runner
rc=0
./nv_ioctl_divsqrt words.txt $SM > summary.txt 2> run.log || rc=\$?
rec "r-rc\$rc"
while read -r l; do rec "r-\$(echo "\$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-120)"; done < summary.txt
while read -r l; do rec "r-log-\$(echo "\$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-110)"; done < <(grep '^# mismatch' run.log | head -n 8)
ok=1
$(summary_tail)
__PAYLOAD__
EOF
tar -C "$W/p" -cz words.txt nv_ioctl_divsqrt | base64 -w 120
