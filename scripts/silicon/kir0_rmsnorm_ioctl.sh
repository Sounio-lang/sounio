#!/usr/bin/env bash
# scripts/silicon/kir0_rmsnorm_ioctl.sh -- NVIDIA side of the kir rmsnorm comparison with no NVIDIA
# userspace: SASS lowered from self-hosted/gpu/kir/rmsnorm.kir by kir0_sass.sio and encoded by
# sass_encode.sio (both Madaros), launched by tests/oracles/sass/nv_ioctl_rmsnorm.cpp, which talks to
# the nvidia / nvidia-uvm kernel modules by ioctl (no libcuda, no ptxas, no CUDA toolkit). Same cases as
# jobs 34077 (R9700), 34083/34084 (cuda_rmsnorm), 34123/34124 (kir PTX), 34133/34135 (SASS via libcuda).
#
# Usage (on a host with the repository at <commit>):
#   kir0_rmsnorm_ioctl.sh <commit> <sm> <gres> [seed] > job.sbatch
#   sm 75 = Quadro RTX 8000 (gres gpu:quadro_rtx_8000:1), sm 89 = L4 (gres gpu:l4:1)
# Self-contained job: words, runner and case generator travel base64-encoded after a marker
# line (nothing may follow the payload), sha256 of each in the header. The node needs only the kernel modules.
set -euo pipefail

# The default-seed reference check that ends the job. Kept in one function so --selftest runs
# the exact text the job runs: a reference sha256 other than REF_SHA must lower ok and make the
# job exit 1 even when both modes match ref.txt and every count holds (the reference itself
# would then have moved, and the stated prediction failed).
ref_tail() {
cat <<TAIL
if [[ $PREDICTED -eq 1 ]]; then
  rs=\$(verdict "\$(sha256sum ref.txt | cut -c1-64)" $REF_SHA)
  rec "r-pred-ref-sha-\$rs"
  [[ "\$rs" == held ]] || ok=0
else
  rec "r-pred-none-seed-$SEED"
fi
rec "r-done-ok\$ok"
# the job succeeds only if both modes exited 0, matched the reference and (default seed) every
# predicted count and the reference sha256 held
[[ \$ok -eq 1 ]] && exit 0
exit 1
TAIL
}

if [[ "${1:-}" == --selftest ]]; then
  T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
  printf 'ref\n' > "$T/ref.txt"
  good="$(sha256sum "$T/ref.txt" | cut -c1-64)"
  run_tail() {  # ok_in, predicted, expected sha -> exit status of the tail
    local PREDICTED=$2 SEED=20261202 REF_SHA=$3
    ( cd "$T" && bash -c "rec() { :; }; verdict() { if [[ \"\$1\" == \"\$2\" ]]; then echo held; else echo failed; fi; }; ok=$1
$(ref_tail)" ) >/dev/null 2>&1
  }
  st=0
  run_tail 1 1 "$good" || { echo "selftest FAILED: matching reference sha refused" >&2; st=1; }
  run_tail 1 1 "$(printf %064d 0)" && { echo "selftest FAILED: changed reference sha accepted" >&2; st=1; }
  run_tail 0 1 "$good" && { echo "selftest FAILED: ok=0 from the modes ignored" >&2; st=1; }
  run_tail 1 0 "$(printf %064d 0)" || { echo "selftest FAILED: non-default seed held to the reference sha" >&2; st=1; }
  [[ $st -eq 0 ]] && echo "kir0_rmsnorm_ioctl selftest passed (2 accepted, 2 refused)."
  exit $st
fi

COMMIT="${1:?commit}"
SM="${2:?sm}"
GRES="${3:?gres}"
SEED="${4:-20261202}"
PREDICTED=0; [[ "$SEED" == 20261202 ]] && PREDICTED=1
REF_SHA=6ca8244bbb77942d40e472556cf76b71e46ec335ff8db97d4fa83181ba126429
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
[[ -z "$(git -C "$ROOT" status --porcelain -- self-hosted/gpu/kir tests/oracles scripts/silicon)" ]] || fail "dirty tree"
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
"$W/kir0_sass" "$ROOT/self-hosted/gpu/kir/rmsnorm.kir" "$SM" >"$W/prog.tsv" || fail "lowering refused rmsnorm.kir"
cmp -s "$W/prog.tsv" "$O/rmsnorm_sm$SM.tsv" || fail "program differs from the committed golden"
"$W/sass_encode" "$W/prog.tsv" >"$W/words.txt" || fail "encoder refused the program"
cmp -s "$W/words.txt" "$O/rmsnorm_sm$SM.words" || fail "words differ from the committed golden"
cp "$W/words.txt" "$W/p/words.txt"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc -o "$W/p/nv_ioctl_rmsnorm" \
  "$O/nv_ioctl_rmsnorm.cpp"
# the nodes run glibc 2.39: refuse a runner that needs newer symbols
MAXG="$(objdump -T "$W/p/nv_ioctl_rmsnorm" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)"
[[ "$(printf '%s\n2.39\n' "$MAXG" | sort -V | tail -1)" == 2.39 ]] || fail "runner needs GLIBC_$MAXG"
g++ -std=c++23 -O2 -static -mfma -ffp-contract=off -Wall -Wextra -Werror -o "$W/p/rmsnorm_cases" "$ROOT/tests/oracles/kir0/rmsnorm_cases.cpp"
strip "$W/p/nv_ioctl_rmsnorm" "$W/p/rmsnorm_cases"
S_K="$(sha256sum "$ROOT/self-hosted/gpu/kir/rmsnorm.kir" | cut -c1-64)"
S_W="$(sha256sum "$W/words.txt" | cut -c1-64)"
S_R="$(sha256sum "$W/p/nv_ioctl_rmsnorm" | cut -c1-64)"
S_C="$(sha256sum "$W/p/rmsnorm_cases" | cut -c1-64)"

cat <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=kir0-rmsnorm-ioctl-sm$SM
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --gres=$GRES
#SBATCH --cpus-per-task=2
#SBATCH --mem=1G
#SBATCH --time=00:20:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/kir0-rmsnorm-ioctl-%j.log
#
# kir rmsnorm with NO NVIDIA userspace: SASS lowered from rmsnorm.kir (sha256 $S_K) by
# self-hosted/gpu/kir/kir0_sass.sio and encoded by sass_encode.sio (both compiled by Madaros),
# launched by nv_ioctl_rmsnorm (C++23): RM objects by ioctl on /dev/nvidiactl, GPU mappings via
# /dev/nvidia-uvm, GPFIFO + USERD + usermode doorbell, QMD written by us. No libcuda, no ptxas,
# no CUDA toolkit; the only NVIDIA code on the path is the open kernel module (595.71.05).
# Commit $COMMIT, sm_$SM, seed $SEED.
# Payload sha256: words.txt $S_W (== tests/oracles/sass/rmsnorm_sm$SM.words, Madaros output)
#                 nv_ioctl_rmsnorm $S_R
#                 rmsnorm_cases $S_C
#
# PREDICTION. Written in claude/backlog/2026-12-04-nvidia-sass-ioctl-front-decision.md
# ("Prediction for milestone 1") before the runtime existed: gpu sha256 == 6ca8244b...,
# nan_canonicalised 0, launches 174, differ 0. Disclosed: interactive smoke runs of this runtime
# (srun, same words and cases, 2026-12-04) already gave that sha on both cards; this job is the
# recorded run with every artifact hashed, not a blind first test.
#  A (host refusal): 174 launches, host_refused 3, differ 0, untouched 3542, nan_canonicalised 0,
#    gpu.txt == ref.txt byte for byte.
#  B (--force-requires): 180 launches, host_refused 0, differ 0, untouched 3542,
#    nan_canonicalised 0, gpu.txt == ref.txt.
#  L the runner records libcuda_mapped 0 (no libcuda / libnvidia-* in /proc/self/maps at exit).
#  Model: the words are the ones jobs 34133/34135 ran through libcuda with the same result; the
#  runtime writes constant bank 0 as the CUDA driver did in jobs 34139/34140 (only the parameters
#  at 0x160 and the zero descriptor at 0x118 are read), so the same bits are expected.
#  Risks named in advance: an RM object refused on this card/driver (exit 3), a QMD field wrong
#  for this arch (timeout, exit 4, or a fault), stale data through the GPU caches (differ != 0).
#
# Results as Slurm step names: r-node-*, r-sha-*, r-a-*, r-b-*, r-pred-*, r-done.
set -uo pipefail
SELF="\$0"
JOB="\${SLURM_JOB_ID:-manual}"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="\$1" true < /dev/null > /dev/null 2>&1 || true; }
die() { rec "r-abort-\$(echo "\$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)"; exit 2; }
WORK="\$(mktemp -d "/tmp/kir0-rmsnorm-ioctl-\$JOB.XXXXXXXX")" && cd "\$WORK" || die mktemp
rec "r-node-\$(hostname | cut -c1-30)"
awk 'f { print } /^__PAYLOAD__\$/ { f = 1 }' "\$SELF" | base64 -d | tar -xz || die payload
[[ "\$(sha256sum words.txt | cut -c1-64)" == "$S_W" ]] || die sha-words
[[ "\$(sha256sum nv_ioctl_rmsnorm | cut -c1-64)" == "$S_R" ]] || die sha-runner
[[ "\$(sha256sum rmsnorm_cases | cut -c1-64)" == "$S_C" ]] || die sha-cases
./rmsnorm_cases gen $SEED > cases.txt || die gen
./rmsnorm_cases ref cases.txt > ref.txt || die ref
rec "r-sha-cases-\$(sha256sum cases.txt | cut -c1-64)"
rec "r-sha-ref-\$(sha256sum ref.txt | cut -c1-64)"
cnt() { sed -n "s/.* \$2 \\([0-9]*\\).*/\\1/p" "\$1" | tail -n 1; }
verdict() { if [[ "\$1" == "\$2" ]]; then echo held; else echo failed; fi; }
ok=1
run_mode() {  # tag, extra flag, predicted counts
  local tag=\$1 flag=\$2 counts=\$3 rc=0
  ./nv_ioctl_rmsnorm words.txt $SM cases.txt \$flag > gpu-\$tag.txt 2> run-\$tag.log || rc=\$?
  rec "r-\$tag-rc\$rc"
  while read -r l; do rec "r-\$tag-\$(echo "\$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-110)"; done < <(tail -n 4 run-\$tag.log)
  rec "r-\$tag-sha-gpu-\$(sha256sum gpu-\$tag.txt | cut -c1-64)"
  local same=0
  if cmp -s gpu-\$tag.txt ref.txt; then same=1; rec "r-\$tag-identical"; else
    rec "r-\$tag-differs-\$(cmp gpu-\$tag.txt ref.txt 2>&1 | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-80)"
  fi
  if [[ $PREDICTED -eq 1 ]]; then
    for kv in \$counts; do
      local k=\${kv%%:*} want=\${kv#*:} got
      got=\$(cnt run-\$tag.log \$k)
      rec "r-pred-\$tag-\$k-want\$want-got\${got:-none}-\$(verdict "\$got" "\$want")"
      [[ "\$got" == "\$want" ]] || ok=0
    done
    rec "r-pred-\$tag-identical-\$(verdict \$same 1)"
  fi
  [[ \$rc -eq 0 && \$same -eq 1 ]] || ok=0
}
run_mode a "" "launches:174 host_refused:3 differ:0 untouched:3542 nan_canonicalised:0 libcuda_mapped:0"
run_mode b --force-requires "launches:180 host_refused:0 differ:0 untouched:3542 nan_canonicalised:0 libcuda_mapped:0"
$(ref_tail)
__PAYLOAD__
EOF
tar -C "$W/p" -cz words.txt nv_ioctl_rmsnorm rmsnorm_cases | base64 -w 120
