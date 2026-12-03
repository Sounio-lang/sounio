#!/usr/bin/env bash
# scripts/silicon/kir0_rmsnorm_cuda.sh -- build the NVIDIA side of the kir rmsnorm
# comparison: the production PTX kernel cuda_rmsnorm (stdlib/llm/ptx_kernels_sm80.sio,
# emitted by Madaros-compiled Sounio) over the same cases as the gfx1201 job.
#
# Usage (on the Slurm login host t560):
#   kir0_rmsnorm_cuda.sh <commit> <sm> <gres> [seed] > job.sbatch
#   sm 75 = Quadro RTX 8000 (gres gpu:quadro_rtx_8000:1), sm 89 = L4 (gres gpu:l4:1)
# The job is self-contained: PTX module, runner and case generator travel base64-encoded
# after a marker line, sha256 of each in the header. The node needs libcuda only.
set -euo pipefail

COMMIT="${1:?commit}"
SM="${2:?sm}"
GRES="${3:?gres}"
SEED="${4:-20261202}"
PREDICTED=0; [[ "$SEED" == 20261202 ]] && PREDICTED=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
[[ -z "$(git -C "$ROOT" status --porcelain -- stdlib/llm tests/oracles scripts/silicon)" ]] || fail "dirty tree"
case "$SM" in 75|89) ;; *) fail "sm must be 75 or 89" ;; esac
W="$(mktemp -d)"
trap 'rm -rf "$W"' EXIT
SOUNIO_SOUC_ENGINE=madaros "$ROOT/bin/souc" compile "$ROOT/tests/oracles/kir0/ptx_rmsnorm_dump.sio" -o "$W/ptxdump" >"$W/souc.log" 2>&1 \
  || { tail -20 "$W/souc.log" >&2; fail "Madaros: ptx_rmsnorm_dump.sio"; }
grep -q '^Madaros v' "$W/souc.log" || fail "ptx_rmsnorm_dump.sio not compiled by Madaros"
chmod +x "$W/ptxdump"
mkdir "$W/p"
"$W/ptxdump" >"$W/all.txt"
if [[ "$SM" == 75 ]]; then
  awk '/^\/\/@@SPLIT@@$/ { exit } { print }' "$W/all.txt" >"$W/p/module.ptx"
else
  awk 'f { print } /^\/\/@@SPLIT@@$/ { f = 1 }' "$W/all.txt" >"$W/p/module.ptx"
fi
grep -q '^.visible .entry cuda_rmsnorm($' "$W/p/module.ptx" || fail "module has no cuda_rmsnorm entry"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc -o "$W/p/cuda_rmsnorm_runner" \
  "$ROOT/tests/oracles/kir0/cuda_rmsnorm_runner.cpp" -ldl
# the nodes run glibc 2.39: refuse a runner that needs newer symbols
MAXG="$(objdump -T "$W/p/cuda_rmsnorm_runner" | grep -o 'GLIBC_[0-9.]*' | sed 's/GLIBC_//' | sort -uV | tail -1)"
[[ "$(printf '%s\n2.39\n' "$MAXG" | sort -V | tail -1)" == 2.39 ]] || fail "runner needs GLIBC_$MAXG"
g++ -std=c++23 -O2 -static -mfma -ffp-contract=off -Wall -Wextra -Werror -o "$W/p/rmsnorm_cases" "$ROOT/tests/oracles/kir0/rmsnorm_cases.cpp"
strip "$W/p/cuda_rmsnorm_runner" "$W/p/rmsnorm_cases"
S_M="$(sha256sum "$W/p/module.ptx" | cut -c1-64)"
S_E="$(awk '/^.visible .entry cuda_rmsnorm\($/,/^}$/' "$W/p/module.ptx" | sha256sum | cut -c1-64)"
S_R="$(sha256sum "$W/p/cuda_rmsnorm_runner" | cut -c1-64)"
S_C="$(sha256sum "$W/p/rmsnorm_cases" | cut -c1-64)"

cat <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=kir0-rmsnorm-cuda-sm$SM
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --gres=$GRES
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/kir0-rmsnorm-cuda-%j.log
#
# NVIDIA side of the kir rmsnorm comparison: production PTX cuda_rmsnorm, module emitted by
# Madaros-compiled Sounio (emit_qwen3_cuda_runner_ptx_for_sm($SM, 12000)), JIT by the driver.
# Commit $COMMIT, sm_$SM, seed $SEED.
# Payload sha256: module.ptx $S_M
#                 cuda_rmsnorm entry text $S_E
#                 cuda_rmsnorm_runner $S_R
#                 rmsnorm_cases $S_C
#
# PREDICTION (written before submission, 2026-12-03)
#  P1  The device is sm_$SM with driver >= 12.0; the module JIT-compiles; 87 cases launch
#      twice each (174 launches, differ 0); the 3 cases that violate \`requires\` are not
#      launched (host_refused 3: cuda_rmsnorm does not check the precondition).
#  P2  gpu.txt == ref.txt byte for byte, ref sha256 6ca8244bbb77942d... (the same file the
#      R9700 matched in job 34077): untouched 3542, and nan_canonicalised exactly 734, i.e.
#      every NaN element of the reference comes out of the GPU as a non-0x7FC00000 NaN
#      (PTX arithmetic returns the canonical NaN 0x7FFFFFFF) and no NaN appears elsewhere.
#  Model: cuda_rmsnorm and rmsnorm.kir are the same computation step for step: per-lane
#  fma.rn.ftz over i = lane + 32k from +0, shfl.bfly 16 8 4 2 1 with add.rn.ftz,
#  cvt.rn.f32.u64 dim, div.rn.ftz, add eps (low word), sqrt.rn.ftz, div.rn.ftz 1/r,
#  (x * inv) * w with mul.rn.ftz, bf16 by shift, variant flag tested on all 64 bits.
#  .rn.ftz ops are correctly rounded with subnormal inputs and results flushed, which is
#  x86 MXCSR FTZ|DAZ (on the RTX 8000: llm_v2_adversarial_ftz, bit-exact on mul/fma/div/sqrt).
#  Risks named in advance: the canonical NaN of this GPU is not 0x7FFFFFFF in some path
#  (count != 734 while P2 still holds); a JIT difference between drivers (none expected
#  for .rn ops).
#
# Results as Slurm step names: r-node-*, r-sha-*, r-run-rc*, r-run-*, r-p2-*, r-pred-*, r-done.
set -uo pipefail
SELF="\$0"
JOB="\${SLURM_JOB_ID:-manual}"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="\$1" true < /dev/null > /dev/null 2>&1 || true; }
die() { rec "r-abort-\$(echo "\$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-60)"; exit 2; }
WORK="\$(mktemp -d "/tmp/kir0-rmsnorm-cuda-\$JOB.XXXXXXXX")" && cd "\$WORK" || die mktemp
rec "r-node-\$(hostname | cut -c1-30)"
awk 'f { print } /^__PAYLOAD__\$/ { f = 1 }' "\$SELF" | base64 -d | tar -xz || die payload
[[ "\$(sha256sum module.ptx | cut -c1-64)" == "$S_M" ]] || die sha-module
[[ "\$(sha256sum cuda_rmsnorm_runner | cut -c1-64)" == "$S_R" ]] || die sha-runner
[[ "\$(sha256sum rmsnorm_cases | cut -c1-64)" == "$S_C" ]] || die sha-cases
./rmsnorm_cases gen $SEED > cases.txt || die gen
./rmsnorm_cases ref cases.txt > ref.txt || die ref
rec "r-sha-cases-\$(sha256sum cases.txt | cut -c1-64)"
rec "r-sha-ref-\$(sha256sum ref.txt | cut -c1-64)"
rc=0
./cuda_rmsnorm_runner module.ptx $SM cases.txt > gpu.txt 2> run.log || rc=\$?
rec "r-run-rc\$rc"
while read -r l; do rec "r-run-\$(echo "\$l" | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-110)"; done < <(tail -n 4 run.log)
rec "r-sha-gpu-\$(sha256sum gpu.txt | cut -c1-64)"
p2=0
if cmp -s gpu.txt ref.txt; then
  p2=1
  rec "r-p2-identical"
else
  tok() { awk '/^case/ { c = \$2; k = 0; next } { for (i = 1; i <= NF; i++) print c, k++, \$i }' "\$1"; }
  paste -d' ' <(tok gpu.txt) <(tok ref.txt) > pairs.txt
  n=\$(awk '\$3 != \$6 || \$1 != \$4 { n++ } END { print n + 0 }' pairs.txt)
  rec "r-p2-mismatch-elements-\$n-of-\$(wc -l < pairs.txt)"
  awk '\$3 != \$6 || \$1 != \$4 { print "case" \$1 "-el" \$2 "-gpu" \$3 "-ref" \$6 }' pairs.txt | head -5 | while read -r l; do rec "r-p2-first-\$l"; done
fi
# Component verdicts of P1/P2. The counts are predicted only for the default seed; they are
# recorded, not gated: success stays rc 0 and cmp-identical (normalised equality). Raw bit
# identity holds everywhere except the NaN elements counted by nan_canonicalised.
cnt() { sed -n "s/.* \$1 \\([0-9]*\\).*/\\1/p" run.log | tail -n 1; }
verdict() { if [[ "\$1" == "\$2" ]]; then echo held; else echo failed; fi; }
if [[ $PREDICTED -eq 1 ]]; then
  for kv in launches:174 host_refused:3 differ:0 untouched:3542 nan_canonicalised:734; do
    k=\${kv%%:*}; want=\${kv#*:}; got=\$(cnt \$k)
    rec "r-pred-\$k-want\$want-got\${got:-none}-\$(verdict "\$got" "\$want")"
  done
  rec "r-pred-ref-sha-\$(verdict "\$(sha256sum ref.txt | cut -c1-64)" 6ca8244bbb77942d40e472556cf76b71e46ec335ff8db97d4fa83181ba126429)"
  rec "r-pred-p2-identical-\$(verdict \$p2 1)"
else
  rec "r-pred-none-seed-$SEED"
fi
rec "r-done"
# the job succeeds only if the runner exited 0 and the output equals the reference
if [[ \$rc -eq 0 && \$p2 -eq 1 ]]; then exit 0; fi
exit 1
__PAYLOAD__
EOF
tar -C "$W/p" -cz module.ptx cuda_rmsnorm_runner rmsnorm_cases | base64 -w 120
