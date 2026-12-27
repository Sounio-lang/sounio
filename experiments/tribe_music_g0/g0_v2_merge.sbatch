#!/usr/bin/env bash
#SBATCH --job-name=tribe-g0-agy-v2-merge
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music-g0/agy/v2/logs/tribe-g0-agy-v2-merge-%j.out
#SBATCH --error=/orangefs/training/claude/tribe-music-g0/agy/v2/logs/tribe-g0-agy-v2-merge-%j.err
#
# G0 v2 merge/analyze job. Submit after the 12-task v2 array.
# It records the pre-registered V2-P1/P2/P3 predictions, reports G-P2 as the
# v1 anomaly, and gates only on V2-P1 and V2-P3 (plus twin agreement).

set -uo pipefail
HEAD_C="96241c39ebbdbc0674ad84a033ce881185c30901"
REMOTE="https://github.com/Sounio-lang/sounio.git"
BRANCH="research/tribe-music-g0-agy"
CELLS=(2 6 11 15 20 24 29 33 38 42 47 51)
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/tribe-g0-agy-v2-merge-${JOB}"
BASE="/orangefs/training/claude/tribe-music-g0/agy/v2"
SHARDS="$BASE/shards"
SELF="$0"

die() { echo "BLOCKED: $*" >&2; exit 2; }
mkdir -p "$WORK/home" "$BASE" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
ulimit -s unlimited 2>/dev/null || true
CA="$WORK/ca.crt"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die no-ca

D="$WORK/src"
git init -q "$D" || die git-init
( git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_C" \
  || git -C "$D" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "refs/heads/$BRANCH" ) > "$WORK/fetch.log" 2>&1 || die git-fetch
git -C "$D" -c advice.detachedHead=false checkout -q --detach "$HEAD_C" > "$WORK/checkout.log" 2>&1 || die git-checkout
[[ "$(git -C "$D" rev-parse HEAD)" == "$HEAD_C" ]] || die head-mismatch
cd "$D" || die cd-source
bash scripts/lib/materialize_madaros_prebuilt.sh > "$WORK/materialize.log" 2>&1 || die materialize
export SOUNIO_STDLIB_PATH="$D/stdlib"
./bin/souc compile experiments/tribe_music_g0/g0_analyze_v2.sio -o "$WORK/g0_analyze_sio" > "$WORK/build-ana-sio.log" 2>&1 || die build-ana-sio
if command -v g++ >/dev/null 2>&1; then
  CXX=(g++)
elif command -v clang++ >/dev/null 2>&1; then
  CXX=(clang++)
elif [[ -x /orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig ]]; then
  export ZIG_GLOBAL_CACHE_DIR="$WORK/zig-cache" ZIG_LOCAL_CACHE_DIR="$WORK/zig-local-cache"
  CXX=(/orangefs/training/llm-granite-n10/tooling/zig-x86_64-linux-0.15.2/zig c++)
else
  die no-cxx
fi
"${CXX[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror experiments/tribe_music_g0/g0_analyze_v2.cpp -o "$WORK/g0_analyze_cpp" > "$WORK/build-ana-cpp.log" 2>&1 || die build-ana-cpp
"${CXX[@]}" -std=c++23 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror experiments/tribe_music_g0/g0_sim.cpp -o "$WORK/g0_sim_cpp" > "$WORK/build-sim-cpp.log" 2>&1 || die build-sim-cpp

head -1 <("$WORK/g0_sim_cpp" --v2 --cell 2 --rep-start 0 --rep-end 0) > "$WORK/header.tsv" || die header
cp "$WORK/header.tsv" "$WORK/full_sio.tsv"
cp "$WORK/header.tsv" "$WORK/full_cpp.tsv"
for cell in "${CELLS[@]}"; do
  [[ -s "$SHARDS/cell_${cell}_sio.tsv" && -s "$SHARDS/cell_${cell}_cpp.tsv" ]] || die missing-cell-${cell}
  cat "$SHARDS/cell_${cell}_sio.tsv" >> "$WORK/full_sio.tsv"
  cat "$SHARDS/cell_${cell}_cpp.tsv" >> "$WORK/full_cpp.tsv"
done
[[ "$(($(wc -l < "$WORK/full_sio.tsv") - 1))" -eq 2400 ]] || die sio-rows
[[ "$(($(wc -l < "$WORK/full_cpp.tsv") - 1))" -eq 2400 ]] || die cpp-rows

"$WORK/g0_analyze_sio" --sio "$WORK/full_sio.tsv" --cpp "$WORK/full_cpp.tsv" > "$WORK/full_analyze_sio.txt" 2>&1; rc_sio=$?
"$WORK/g0_analyze_cpp" --sio "$WORK/full_sio.tsv" --cpp "$WORK/full_cpp.tsv" > "$WORK/full_analyze_cpp.txt" 2>&1; rc_cpp=$?
grep -q '^AGREEMENT.*verdict=PASS' "$WORK/full_analyze_sio.txt" || die sio-agreement
grep -q '^AGREEMENT.*verdict=PASS' "$WORK/full_analyze_cpp.txt" || die cpp-agreement
grep -q '^GATE_V2' "$WORK/full_analyze_sio.txt" || die sio-gate-line
grep -q '^GATE_V2' "$WORK/full_analyze_cpp.txt" || die cpp-gate-line

cp "$WORK/full_sio.tsv" "$BASE/full_sio.tsv.tmp" && mv "$BASE/full_sio.tsv.tmp" "$BASE/full_sio.tsv" || die publish-sio
cp "$WORK/full_cpp.tsv" "$BASE/full_cpp.tsv.tmp" && mv "$BASE/full_cpp.tsv.tmp" "$BASE/full_cpp.tsv" || die publish-cpp
cp "$WORK/full_analyze_sio.txt" "$BASE/full_analyze_sio.txt.tmp" && mv "$BASE/full_analyze_sio.txt.tmp" "$BASE/full_analyze_sio.txt" || die publish-ana-sio
cp "$WORK/full_analyze_cpp.txt" "$BASE/full_analyze_cpp.txt.tmp" && mv "$BASE/full_analyze_cpp.txt.tmp" "$BASE/full_analyze_cpp.txt" || die publish-ana-cpp
( cd "$BASE" && sha256sum full_sio.tsv full_cpp.tsv full_analyze_sio.txt full_analyze_cpp.txt > SHA256SUMS ) || die sha256
echo "ANALYZER_RC sio=$rc_sio cpp=$rc_cpp"
grep -E '^(V2_P1|V2_P2|V2_P3|G-P3|PRED_GP2|GATE_V2)' "$BASE/full_analyze_sio.txt"
exit 0
__CA_BUNDLE__
