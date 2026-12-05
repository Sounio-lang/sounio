#!/usr/bin/env bash
# scripts/silicon/cbank_dump.sh -- MEASUREMENT for the Sounio ioctl runtime (NVIDIA SASS M1,
# step 2): what the CUDA driver writes into constant bank 0 for a kernel launch, so that the
# no-libcuda runtime can write the same bytes itself (above all the global-memory descriptor at
# c[0x0][0x118] that ULDC.64 UR4 reads on sm_89, and the parameter area at 0x160).
#
#   cbank_dump.sh <commit> <sm> <gres> <ptxas> > job.sbatch
#
# The dump program (tests/oracles/sass/cbank_dump_sm<sm>.tsv: one warp copies
# c[0x0][0x000..0x1ff] to the buffer in parameter k0) is encoded by the C++23 twin of the
# Sounio encoder and spliced into the committed ptxas carrier (tests/oracles/sass/
# carrier.sha256); tests/oracles/sass/cbank_dump.cpp launches it through libcuda. Every dumped
# dword is recorded as a Slurm step name r-c<offset>-<value>.
set -euo pipefail
COMMIT="${1:?commit}"; SM="${2:?sm}"; GRES="${3:?gres}"; PTXAS="${4:?ptxas}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
O="$ROOT/tests/oracles/sass"
fail() { echo "FAIL: $*" >&2; exit 1; }
[[ "$(git -C "$ROOT" rev-parse HEAD)" == "$COMMIT" ]] || fail "checkout is not $COMMIT"
case "$SM" in 75|89) ;; *) fail "sm must be 75 or 89" ;; esac
W="$(mktemp -d)"; trap 'rm -rf "$W"' EXIT
mkdir "$W/p"
"$PTXAS" -O3 -arch="sm_$SM" "$O/carrier_rmsnorm.ptx" -o "$W/carrier.cubin"
S_CAR="$(sha256sum "$W/carrier.cubin" | cut -c1-64)"
grep -q "^$S_CAR  sm_$SM$" "$O/carrier.sha256" || fail "carrier sha256 $S_CAR is not the committed sm_$SM carrier"
g++ -std=c++23 -O2 -o "$W/twin" "$O/encode_twin.cpp"
g++ -std=c++23 -O2 -o "$W/splice" "$O/cubin_splice.cpp"
"$W/twin" "$O/cbank_dump_sm$SM.tsv" > "$W/dump.words"
"$W/splice" "$W/carrier.cubin" rmsnorm "$W/dump.words" "$W/p/dump.cubin"
g++ -std=c++23 -O2 -Wall -Wextra -Werror -static-libstdc++ -static-libgcc -o "$W/p/cbank_dump" "$O/cbank_dump.cpp" -ldl
strip "$W/p/cbank_dump"
S_D="$(sha256sum "$W/p/cbank_dump" | cut -c1-64)"; S_C="$(sha256sum "$W/p/dump.cubin" | cut -c1-64)"
cat <<EOF
#!/usr/bin/env bash
#SBATCH --job-name=cbank-dump-sm$SM
#SBATCH --no-requeue
#SBATCH --partition=gpu-orangefs
#SBATCH --gres=$GRES
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:15:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/cbank-dump-%j.log
#
# MEASUREMENT: constant bank 0 as the CUDA driver fills it. Commit $COMMIT, sm_$SM.
# Payload sha256: cbank_dump $S_D
#                 dump.cubin $S_C (carrier $S_CAR, .text = cbank_dump_sm$SM.tsv)
# PREDICTION (written before submission, 2026-12-04):
#  P1 the launch succeeds and every dword of the buffer is overwritten (no 0xabababab left).
#  P2 parameter area: 0x160/0x164 = buffer address lo/hi; 0x168..0x19f = markers k1..k7,
#     k_i = 0x1000000000000000*i + 0x0101010101010101*i, as little-endian dword pairs.
#  P3 sm_89: c[0x0][0x118..0x11f] is nonzero (the descriptor ULDC.64 UR4 loads for LDG/STG.E);
#     its bits are what this job measures. Other offsets: unpredicted, recorded.
#  Model: nvdisasm of the ptxas carrier reads k0 at c[0x0][0x160] and UR4 at c[0x0][0x118].
set -uo pipefail
JOB="\${SLURM_JOB_ID:-manual}"
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="\$1" true < /dev/null > /dev/null 2>&1 || true; }
W="\$(mktemp -d "/tmp/cbank-dump-\$JOB.XXXXXXXX")" && cd "\$W" || exit 2
rec "r-node-\$(hostname | cut -c1-30)"
awk 'f { print } /^__PAYLOAD__\$/ { f = 1 }' "\$0" | base64 -d | tar -xz || { rec r-abort-payload; exit 2; }
[[ "\$(sha256sum cbank_dump | cut -c1-64)" == "$S_D" && "\$(sha256sum dump.cubin | cut -c1-64)" == "$S_C" ]] || { rec r-abort-sha; exit 2; }
rc=0; ./cbank_dump dump.cubin $SM > out.txt 2> err.txt || rc=\$?
rec "r-rc\$rc"
rec "r-err-\$(head -c 100 err.txt | tr -c 'A-Za-z0-9_.:=-' '_')"
rec "r-sha-out-\$(sha256sum out.txt | cut -c1-64)"
rec "r-hdr-\$(head -1 out.txt | tr -c 'A-Za-z0-9_.:=-' '_' | cut -c1-110)"
while read -r off val; do [[ "\$off" == \#* ]] && continue; rec "r-c\${off}-\${val}"; done < out.txt
exit \$rc
__PAYLOAD__
EOF
tar -C "$W/p" -cz cbank_dump dump.cubin | base64 -w 120
