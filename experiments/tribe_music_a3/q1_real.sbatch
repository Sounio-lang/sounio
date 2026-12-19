#!/bin/bash
#SBATCH --job-name=sato-a3-q1-real
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q1/real/job-%j.log
# [Sato] A3 Q1, the one run on real data. Both implementations were frozen before any real number:
#   Sounio 2ab7fa895e1880feea72f556ecea32d37e7d1c10, C++23 41df06ce9c0fb5eb322452eb79d901afa1794b40.
#   Synthetic agreement: 39,260 rows, largest difference 4.3e-15.
# Scientific predictions Q1-P1..P8: pre-registration of 2026-12-18 (project doc); not repeated here in other words.
# Run predictions: about 25 min in all, under 10 GiB (Sounio took 20 min and 7.2 GB on the synthetic tree,
#   which has the same size); 39,260 rows each; agreement within 1e-9 on every row; no file refused.
set -euo pipefail
BASE=/orangefs/training/claude/tribe-music
Q=$BASE/a3-q1
SIO=2ab7fa895e1880feea72f556ecea32d37e7d1c10
CPP=41df06ce9c0fb5eb322452eb79d901afa1794b40
W=/tmp/sato-a3-q1-real-$SLURM_JOB_ID
mkdir -p "$W/home"; trap 'rm -rf "$W"' EXIT; export HOME=$W/home
test ! -e "$Q/real/sio.tsv"; test ! -e "$Q/real/cpp.tsv"
echo "node $(hostname) start $(date -Is)"
test -s "$Q/preds/meta.json"
for s in true wrongtrack indexplus1; do for r in 1 2 3 4 5 6; do test "$(stat -c %s "$Q/preds/$s-run-0$r.f32")" = 50390640; done; done
(cd "$Q/preds" && sha256sum *.f32 meta.json) | tee "$Q/real/preds-used.sha256"
(cd "$Q/loud" && sha256sum -c SHA256SUMS)
git init -q "$W/r"; cd "$W/r"
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$SIO"; git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SIO"
export SOUNIO_SOUC_ENGINE=madaros; ulimit -s unlimited
./bin/souc --version
./bin/souc build experiments/tribe_music_a3/q1.sio -o "$W/q1sio" > "$W/build.log" 2>&1 || { tail -40 "$W/build.log"; exit 1; }
source "$Q/cpp/bin/COMMIT_MANIFEST.env"
test "$MANIFEST_COMMIT" = "$CPP"
cp "$Q/cpp/bin/q1-$CPP" "$W/q1cpp"; cp "$Q/cpp/bin/compare-$CPP" "$W/cmp"; chmod +x "$W/q1cpp" "$W/cmp"
test "$(sha256sum "$W/q1cpp" | cut -d' ' -f1)" = "$Q1_BIN_SHA256"
test "$(sha256sum "$W/cmp" | cut -d' ' -f1)" = "$COMPARE_BIN_SHA256"
touch "$W/counts.log"
rcs=0; rcc=0
"$W/q1sio" "$BASE" "$W/counts.log" > "$W/sio.tsv" & ps=$!
"$W/q1cpp" "$BASE" "$W/cpp.tsv" > "$W/cpp.log" 2>&1 & pc=$!
wait $pc || rcc=$?; echo "cpp rc $rcc $(date -Is)"; cat "$W/cpp.log"
wait $ps || rcs=$?; echo "sio rc $rcs $(date -Is)"; cat "$W/counts.log"
if [ $rcs != 0 ] || [ $rcc != 0 ]; then tail -5 "$W/sio.tsv"; exit 1; fi
cp "$W/sio.tsv" "$Q/real/sio.tsv"; cp "$W/cpp.tsv" "$Q/real/cpp.tsv"
wc -l "$Q"/real/*.tsv; sha256sum "$Q"/real/*.tsv
"$W/cmp" "$Q/real/sio.tsv" "$Q/real/cpp.tsv" > "$Q/real/compare.txt" && echo AGREE || { echo DISAGREE; tail -60 "$Q/real/compare.txt"; exit 3; }
tail -1 "$Q/real/compare.txt"
echo "end $(date -Is)"
