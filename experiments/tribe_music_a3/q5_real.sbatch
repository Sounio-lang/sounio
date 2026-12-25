#!/bin/bash
#SBATCH --job-name=sato-a3-q5-real
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/tribe-music/a3-q5/real/job-%j.log
# [Sato] A3 Q5, the one run on real data. Both programs frozen on synthetic data only.
# Gate inside the job: the two synthetic tables must agree to 1e-9, or the real data is not opened.
# Scientific predictions: pre-registration of 2026-12-22 (project doc).
# Run predictions: C++ under 3 min; Sounio 40 min to 3 h; under 16 GiB; 2,615 rows each;
#   agreement within 1e-9; Q4 values on AUD reproduced within 1e-9 (R-P1).
set -euo pipefail
BASE=/orangefs/training/claude/tribe-music
Q=$BASE/a3-q5
SIO=48f2a0f5eab52ee710788c160b014b8d2e01a274
CPP=1ec38c2d0487c228eababd3aff1316f3b1a3a375
W=/tmp/sato-a3-q5-real-$SLURM_JOB_ID
mkdir -p "$W/home"; trap 'rm -rf "$W"' EXIT; export HOME=$W/home
test ! -e "$Q/real/sio.tsv"; test ! -e "$Q/real/cpp.tsv"
echo "node $(hostname) start $(date -Is)"
echo "696eba8bc5b111068e1358915a5043367c96de0a5670c92489cc29fb7500b1a2  $Q/CONTRACT.md" | sha256sum -c
cp "$Q/cpp/bin/q5-$CPP" "$W/q5cpp"; cp "$Q/cpp/bin/q5_compare-$CPP" "$W/cmp"; chmod +x "$W/q5cpp" "$W/cmp"
echo "2d5f5cf63f48ccfdd5d493db1d793c3a020d12d4c4a2f01a50e4a09d8307897d  $W/q5cpp" | sha256sum -c
echo "f9cae5fae5e9fd2dba2027aa8619c85cb8f2712bf16fa2f785161bd5e5539f2c  $W/cmp" | sha256sum -c
sha256sum "$Q/sio/results.tsv" "$Q/cpp/results.tsv"
if "$W/cmp" "$Q/sio/results.tsv" "$Q/cpp/results.tsv" > "$Q/real/compare-synthetic.txt" 2>&1; then echo "SYNTHETIC AGREE"; else echo "SYNTHETIC DISAGREE, real data not opened"; tail -40 "$Q/real/compare-synthetic.txt"; exit 3; fi
tail -1 "$Q/real/compare-synthetic.txt"
(cd "$BASE/a3-q1/preds" && sha256sum true-run-0?.f32) > "$W/preds.now"
grep 'true-run' "$BASE/a3-q1/real/preds-used.sha256" | diff - "$W/preds.now" && echo "predictions are those of Q1"
(cd "$BASE/a3-q1/loud" && sha256sum run-0?.txt)
git init -q "$W/r"; cd "$W/r"
git fetch -q --depth=1 https://github.com/Sounio-lang/sounio.git "$SIO"; git checkout -q --detach FETCH_HEAD
test "$(git rev-parse HEAD)" = "$SIO"
export SOUNIO_SOUC_ENGINE=madaros; ulimit -s unlimited
./bin/souc --version
./bin/souc build experiments/tribe_music_a3/q5.sio -o "$W/q5sio" > "$W/build.log" 2>&1 || { tail -40 "$W/build.log"; exit 1; }
rcc=0; rcs=0
SATO_Q5_THREADS=16 "$W/q5cpp" "$BASE" "$W/cpp.tsv" > "$W/cpp.log" 2>&1 || rcc=$?
echo "cpp rc $rcc $(date -Is)"; cp "$W/cpp.log" "$Q/real/cpp.log"; [ $rcc = 0 ]
touch "$W/counts.log"
"$W/q5sio" "$BASE" "$W/counts.log" > "$W/sio.tsv" || rcs=$?
echo "sio rc $rcs $(date -Is)"; cat "$W/counts.log"; [ $rcs = 0 ]
cp "$W/sio.tsv" "$Q/real/sio.tsv"; cp "$W/cpp.tsv" "$Q/real/cpp.tsv"
wc -l "$Q"/real/*.tsv; sha256sum "$Q"/real/*.tsv
if "$W/cmp" "$Q/real/sio.tsv" "$Q/real/cpp.tsv" > "$Q/real/compare.txt" 2>&1; then echo AGREE; else echo DISAGREE; tail -60 "$Q/real/compare.txt"; exit 4; fi
tail -1 "$Q/real/compare.txt"
for t in sio cpp; do for q in sio cpp; do if "$W/cmp" --q4 "$Q/real/$t.tsv" "$BASE/a3-q4/real/$q.tsv" > "$Q/real/q4-$t-$q.txt" 2>&1; then echo "R-P1 $t against Q4 $q HELD"; else echo "R-P1 $t against Q4 $q FAILED"; fi; tail -1 "$Q/real/q4-$t-$q.txt"; done; done
echo "end $(date -Is)"
