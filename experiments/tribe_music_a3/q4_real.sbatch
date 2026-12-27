#!/bin/bash
#SBATCH --job-name=sato-a3-q4-real
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q4/real/job-%j.log
# [Sato] A3 Q4, the one run on real data. Sounio 2b2311f2bf1cff3e957d981992c713ebd7a27d64, C++23 ff85295d1989a268835191cc5e5c4928c3eff75a, both frozen before any real residual.
# Gate inside the job: the two synthetic tables must agree to 1e-9, or the real data is not opened.
# Scientific predictions: pre-registration of 2026-12-19 (project doc), with its addendum.
# Run predictions: C++ under 5 min; Sounio 1 to 4 h (bootstrap on 16 processes); under 32 GiB;
#   2,188 rows each; agreement within 1e-9; no file refused; EL.in_range = 0.
set -euo pipefail
BASE=/orangefs/training/claude/tribe-music
Q=$BASE/a3-q4
SIO=2b2311f2bf1cff3e957d981992c713ebd7a27d64
CPP=ff85295d1989a268835191cc5e5c4928c3eff75a
W=/tmp/sato-a3-q4-real-$SLURM_JOB_ID
mkdir -p "$W/home"; trap 'rm -rf "$W"' EXIT; export HOME=$W/home
test ! -e "$Q/real/sio.tsv"; test ! -e "$Q/real/cpp.tsv"
echo "node $(hostname) start $(date -Is)"
echo "7d60e3eb441ec0ab25b38162dbb2fb54b621f18e565f8ec00b665b11e207d6c3  $Q/CONTRACT.md" | sha256sum -c
source "$Q/cpp/bin/COMMIT_MANIFEST.env"
cp "$Q/cpp/bin/q4-$CPP" "$W/q4cpp"; cp "$Q/cpp/bin/compare-$CPP" "$W/cmp"; chmod +x "$W/q4cpp" "$W/cmp"
test "$(sha256sum "$W/q4cpp" | cut -d' ' -f1)" = 7283a6f9c1218d4da9d4161ba58045e4cf646737b825dc4d86e6dcd10d05d1f3
test "$(sha256sum "$W/cmp" | cut -d' ' -f1)" = 0e938e7652639e62e338d8f4fb44ef4bedec1a7aac6202178aabf4d8b4c2b108
# gate
sha256sum "$Q/sio/results.tsv" "$Q/cpp/results.tsv"
if "$W/cmp" "$Q/sio/results.tsv" "$Q/cpp/results.tsv" > "$Q/real/compare-synthetic.txt"; then echo "SYNTHETIC AGREE"; else echo "SYNTHETIC DISAGREE, real data not opened"; tail -40 "$Q/real/compare-synthetic.txt"; exit 3; fi
tail -1 "$Q/real/compare-synthetic.txt"
(cd "$BASE/a3-q1/preds" && sha256sum true-run-0?.f32) > "$W/preds.now"
grep 'true-run' "$BASE/a3-q1/real/preds-used.sha256" | diff - "$W/preds.now" && echo "predictions are those of Q1"
git init -q "$W/r"; cd "$W/r"
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$SIO"; git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SIO"
export SOUNIO_SOUC_ENGINE=madaros; ulimit -s unlimited
./bin/souc --version
./bin/souc build experiments/tribe_music_a3/q4.sio -o "$W/q4sio" > "$W/build.log" 2>&1 || { tail -40 "$W/build.log"; exit 1; }
rcc=0; rcs=0
"$W/q4cpp" "$BASE" "$W/cpp.tsv" > "$W/cpp.log" 2>&1 || rcc=$?
echo "cpp rc $rcc $(date -Is)"; cat "$W/cpp.log"; [ $rcc = 0 ]
touch "$W/counts.log"
"$W/q4sio" "$BASE" "$W/counts.log" --workers16 > "$W/sio.tsv" || rcs=$?
echo "sio rc $rcs $(date -Is)"; cat "$W/counts.log"; [ $rcs = 0 ]
cp "$W/sio.tsv" "$Q/real/sio.tsv"; cp "$W/cpp.tsv" "$Q/real/cpp.tsv"
wc -l "$Q"/real/*.tsv; sha256sum "$Q"/real/*.tsv
if "$W/cmp" "$Q/real/sio.tsv" "$Q/real/cpp.tsv" > "$Q/real/compare.txt"; then echo AGREE; else echo DISAGREE; tail -60 "$Q/real/compare.txt"; exit 4; fi
tail -1 "$Q/real/compare.txt"
echo "end $(date -Is)"
