#!/usr/bin/env bash
#SBATCH --job-name=l5-joint-near
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --chdir=/tmp
#SBATCH --gres=none
#SBATCH --no-requeue
#SBATCH --output=/orangefs/training/claude/l5-joint-differences-fix/near-final-%j.log
# PREDICTION: see the committed tests/measure/l5_joint_near_identical/output/PREDICTION.md.
# MODEL: near-common-source GLS is ill-conditioned at small e; sequential uses its difference path, while joint uses Jacobi/eigenvector reconstruction.
set -euo pipefail
pin=21ed041f72b765ca4cc9a799fa947de76234b001
out=/orangefs/training/claude/l5-joint-differences-fix/near-final-$SLURM_JOB_ID
work=/tmp/l5-joint-near-identical-$SLURM_JOB_ID
mkdir -p "$out" "$work"/{home,tmp,build,data}
exec > "$out/driver.log" 2>&1
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache" LC_ALL=C
git init -q "$work/src"
cd "$work/src"
git fetch -q --depth 1000 --no-tags https://github.com/Sounio-lang/sounio.git refs/heads/fix/l5-joint-differences
git -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$pin"
printf '%s\n' "$pin" > "$out/commit"
export SOUNIO_STDLIB_PATH="$PWD/stdlib"
libdir=/orangefs/training/claude/l5-joint-near-identical/libs
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
depdir=/orangefs/training/claude/l5-joint-near-identical/deps/unpacked/usr

if test -f /usr/include/gmp.h; then echo "gmp_headers=present" > "$out/arithmetic_environment"; else echo "gmp_headers=absent; using shipped libgmp/libmpfr development headers and static libraries at 512-bit MPFR precision" > "$out/arithmetic_environment"; fi
if command -v rg >/dev/null 2>&1; then echo "rg=present; comparison filtering uses grep" >> "$out/arithmetic_environment"; else echo "rg=absent; comparison filtering uses grep" >> "$out/arithmetic_environment"; fi
CXX=$(command -v g++ || command -v c++ || command -v clang++)
test -n "$CXX"
"$CXX" --version > "$out/cxx-version"
"$CXX" -std=c++23 -O2 -Wall -Wextra -pedantic tests/measure/l5_joint_near_identical/generate_cases.cpp -o "$work/build/generate_cases"
"$CXX" -std=c++23 -O2 -Wall -Wextra -pedantic tests/measure/l5_joint_near_identical/reference.cpp -I"$depdir/include" -I"$depdir/include/x86_64-linux-gnu" -o "$work/build/reference" "$depdir/lib/x86_64-linux-gnu/libmpfr.a" "$depdir/lib/x86_64-linux-gnu/libgmp.a" -lm
"$CXX" -std=c++23 -O2 -Wall -Wextra -pedantic tests/measure/l5_joint_near_identical/analyze.cpp -o "$work/build/analyze"
"$work/build/generate_cases" "$work/data" > "$out/generator.log"
"$work/build/reference" "$work/data/inputs.tsv" "$work/data/reference.tsv" > "$out/reference.log"

./bin/souc --version > "$out/compiler-version"
if test -x ./bin/madaros-linux-x86_64; then sha256sum ./bin/madaros-linux-x86_64 > "$out/compiler-binary.sha256"; else sha256sum ./bin/souc > "$out/compiler-binary.sha256"; fi
export SOUNIO_MADAROS_NOCACHE=1
: > "$out/sounio-check.log"
: > "$work/data/sio-output.tsv"
for source in "$work/data"/measure_*.sio; do
  ./bin/souc check "$source" >> "$out/sounio-check.log" 2>&1
done
start_ns=$(date +%s%N)
rm -f "$work/data/sio-output.tsv"
for source in "$work/data"/measure_*.sio; do
  runlog="$work/data/$(basename "$source" .sio).run.log"
  ./bin/souc run "$source" > "$runlog" 2>&1
  grep '^SIO[[:space:]]' "$runlog" >> "$work/data/sio-output.tsv"
done
end_ns=$(date +%s%N)
printf '%s\n' "$((end_ns-start_ns))" > "$out/sounio-wall-ns"
cp "$work/data"/{inputs.tsv,inputs_bits.tsv,roundtrip.txt,reference.tsv,reference.tsv.stored_total_u.tsv,sio-output.tsv} "$out/"
"$work/build/analyze" "$work/data/reference.tsv" "$work/data/reference.tsv.stored_total_u.tsv" "$work/data/sio-output.tsv" "$work/data/inputs_bits.tsv" "$work/data/report.txt"

cp "$work/data/report.txt" "$out/"
cp "$work/data"/measure_*.sio "$out/"
cp "$work/data"/measure_*.run.log "$out/"

# Holdout: a different seed and a harder family with two far-apart tight pairs,
# mixed private scales, source identities shared across readings, and residuals.
hardout="$out/hard"
harddata="$work/hard"
mkdir -p "$hardout" "$harddata"
hard_seed=0x9e3779b97f4a7c15
"$work/build/generate_cases" "$harddata" "$hard_seed" hard > "$hardout/generator.log"
"$work/build/reference" "$harddata/inputs.tsv" "$harddata/reference.tsv" > "$hardout/reference.log"
: > "$harddata/sio-output.tsv"
for source in "$harddata"/measure_*.sio; do
  ./bin/souc check "$source" >> "$hardout/sounio-check.log" 2>&1
done
for source in "$harddata"/measure_*.sio; do
  runlog="$harddata/$(basename "$source" .sio).run.log"
  ./bin/souc run "$source" > "$runlog" 2>&1
  grep '^SIO[[:space:]]' "$runlog" >> "$harddata/sio-output.tsv"
done
cp "$harddata"/{inputs.tsv,inputs_bits.tsv,roundtrip.txt,reference.tsv,reference.tsv.stored_total_u.tsv,sio-output.tsv} "$hardout/"
"$work/build/analyze" "$harddata/reference.tsv" "$harddata/reference.tsv.stored_total_u.tsv" "$harddata/sio-output.tsv" "$harddata/inputs_bits.tsv" "$harddata/report.txt"
cp "$harddata/report.txt" "$hardout/"
cp "$harddata"/measure_*.sio "$hardout/"
cp "$harddata"/measure_*.run.log "$hardout/"
sha256sum "$work/src/bin/souc" "$work/src/bin/madaros-linux-x86_64" 2>/dev/null > "$out/all-compiler-hashes" || true
find "$out" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$out/SHA256SUMS"
sacct -X -j "$SLURM_JOB_ID" --format=JobID,State,Elapsed,MaxRSS,NodeList,AllocTRES -P > "$out/slurm-accounting.txt" || true
printf '%s\n' "COMPLETED $pin $SLURM_JOB_ID $(hostname)" > "$out/COMPLETED"
