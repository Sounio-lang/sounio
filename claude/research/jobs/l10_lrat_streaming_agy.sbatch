#!/usr/bin/env bash
#SBATCH --job-name=l10-lrat-agy
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/l10-lrat-agy/slurm-%j.out
#SBATCH --error=/orangefs/training/claude/l10-lrat-agy/slurm-%j.err
#
# BRIEF L10-S2 (PQC line 10): LRAT streaming checker in Sounio, scale test.
# Commit under test: c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e
# Prediction commit: 91f3d30d2dcf925a12fc635b299de4b960d3a0a5
# Prediction sha256: ee041a2aa86b05f515e6406243ee34ad612e3dcc92cf7ec6a131e79b86673630
#
# Staged third-party binaries (built statically on t560):
#   cadical rel-3.1.0 (https://github.com/arminbiere/cadical.git @ 6b3d70b9ce00ecbce3f829bab76d185f0e92618c)
#     sha256: e4b27182b8cc777f55c96586bc4bbc8e300a3cee5391a4a1199a79aab60f6d2d
#   cake_lpr v1.0.0 (https://github.com/tanyongkiam/cake_lpr.git @ 033aad53d1733bd4b8ca41cf6f1b5fb5d84f8de2)
#     sha256: b15692611b9bc47527a65cee848608f02a25d4d07e91f1243d4efabc687e7d9f
#
# PREDICTION (registered before any measurement in claude/research/2026-12-07-lrat-streaming-prediction-agy.md):
# Model: LRAT checking cost is the sum over steps of hint-chain length; each hint touches one bounded
# clause found in O(1) by id, so time is linear in total hint count H; memory is linear in the live
# clause set; the existing fixed arrays in stdlib/theorem/lrat.sio cannot hold even the w=4 miter
# so the baseline fails by capacity, not logic.
# - L1: unmodified stdlib/theorem/lrat.sio fails by capacity on w=4 (lrat_add_clause4 returns 0 at
#       CNF clause #129 when LRAT_COUNT == 128 == LRAT_MAX_CLAUSES, and rejects len > 4 / hlen > 4).
# - L2: Sounio streaming checker and C++23 twin return the same verdict on every valid proof
#       (all VERIFIED) and on 1,200 seeded mutations (200 each of hint_dropped, hint_reordered,
#       literal_flipped, clause_id_perturbed, truncated, trailing_junk). Any disagreement is an ANOMALY.
# - L3: log-log slope of check time vs H is 1.0 +- 0.2 for both checkers.
# - L4: Sounio checker time within 30x of the C++23 twin at every width (basis: Madaros native_v2
#       emits x86-64 without LLVM/GCC vectorization/inlining and uses bounds-checked indexing + read_i64/write_i64).
# - L5: Sounio checker peak RSS grows linearly with peak live clauses, <= 8 GiB at the largest width
#       the solver finishes within 2 h.
# - L6: report the first width where solver time dominates and the proof size.

set -uo pipefail

HEAD_FULL="c45ea5b225edb181ea3ad97a5f6b3ffa94fd508e"
PRED_SHA256="ee041a2aa86b05f515e6406243ee34ad612e3dcc92cf7ec6a131e79b86673630"
STAGE="/orangefs/training/claude/l10-lrat-agy"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/l10-lrat-agy-$JOB"
OUT="$STAGE/job-$JOB"
BUNDLE="$STAGE/sounio-$HEAD_FULL.bundle"

rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true </dev/null >/dev/null 2>&1 || true; }
tag() { echo "$*" | tr -c 'A-Za-z0-9_.:=+-' '_' | cut -c1-110; }
sha() { [[ -s "$1" ]] && sha256sum "$1" | awk '{print $1}' || echo none; }

worst_rc=0
update_worst() {
  local rc="$1"
  if [[ "$rc" -ne 0 && "$worst_rc" -eq 0 ]]; then
    worst_rc="$rc"
  elif [[ "$rc" -gt "$worst_rc" ]]; then
    worst_rc="$rc"
  fi
}

publish() {
  mkdir -p "$OUT/anomalies" "$STAGE/results" 2>/dev/null || true
  cp -f "$WORK"/*.log "$WORK"/*.txt "$WORK"/*.tsv "$WORK"/*.out "$WORK"/*.md "$WORK"/*.sha256 "$OUT"/ 2>/dev/null || true
  cp -f "$WORK"/*.txt "$WORK"/*.tsv "$WORK"/*.out "$WORK"/*.md "$WORK"/*.sha256 "$STAGE/results"/ 2>/dev/null || true
  cp -f "$WORK/data/"*.cnf "$OUT"/ 2>/dev/null || true
  for lf in "$WORK/data/"*.lrat; do
    [[ -f "$lf" ]] || continue
    local sz
    sz=$(stat -c%s "$lf")
    if (( sz <= 536870912 )); then
      cp -f "$lf" "$OUT"/ 2>/dev/null || true
    fi
  done
  if [[ -f "$STAGE/slurm-$JOB.out" ]]; then
    cp -f "$STAGE/slurm-$JOB.out" "$OUT/slurm-$JOB.out" 2>/dev/null || true
  fi
  if [[ -f "$STAGE/slurm-$JOB.err" ]]; then
    cp -f "$STAGE/slurm-$JOB.err" "$OUT/slurm-$JOB.err" 2>/dev/null || true
  fi
  (cd "$OUT" && find . -maxdepth 2 -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS) 2>/dev/null || true
  rm -rf -- "$WORK" 2>/dev/null || true
}

die() {
  echo "FATAL: $*" >&2
  rec "r-abort-$(tag "$*")"
  worst_rc=2
  publish
  exit 2
}

mkdir -p "$WORK/home" "$WORK/tmp" "$WORK/bin" "$WORK/data" "$OUT/anomalies" || die mkdir
trap publish EXIT

export HOME="$WORK/home"
export XDG_CACHE_HOME="$WORK/home/.cache"
export TMPDIR="$WORK/tmp"
export LC_ALL=C
unset SOUNIO_SOUC_BIN SOUNIO_SOUC_ENGINE SOUNIO_MADAROS_BIN MADAROS_RAW_BIN SOUNIO_REQUIRE_COMMITTED_MADAROS
ulimit -s unlimited 2>/dev/null || true

printf 'job_id=%s\nnode=%s\npartition=%s\nqos=%s\ncpus=%s\nmem=%s\nutc_start=%s\n' \
  "$JOB" "$(hostname)" "${SLURM_JOB_PARTITION:-unknown}" "${SLURM_JOB_QOS:-unknown}" \
  "${SLURM_CPUS_PER_TASK:-unknown}" "${SLURM_MEM_PER_NODE:-unknown}" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
  | tee "$WORK/allocation.txt"
rec "r-node-$(tag "$(hostname)")-cpus$(nproc)"

# Verify pre-registered prediction digest
(cd "$STAGE" && sha256sum -c PREDICTION.sha256) > "$WORK/prediction_verify.log" 2>&1 || die prediction_sha
[[ "$(sha "$STAGE/2026-12-07-lrat-streaming-prediction-agy.md")" == "$PRED_SHA256" ]] || die prediction_mismatch

# Copy and verify staged binaries
cp -f "$STAGE/bin/"* "$WORK/bin/" || die bincopy
chmod 755 "$WORK/bin/"*
(cd "$WORK/bin" && sha256sum -c "$STAGE/binaries.sha256") > "$WORK/staged_bins.log" 2>&1 || die binsha
(cd "$STAGE" && sha256sum -c bundle.sha256) > "$WORK/bundle_verify.log" 2>&1 || die bundlesha

# Clone exact commit from staged bundle
SRC="$WORK/src"
git clone -q "$BUNDLE" "$SRC" || die clone
git -C "$SRC" -c advice.detachedHead=false checkout -q --detach "$HEAD_FULL" || die checkout
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$HEAD_FULL" ]] || die head_mismatch
git -C "$SRC" diff --exit-code stdlib/theorem/lrat.sio || die baseline_modified
rec "r-commit-${HEAD_FULL:0:12}"

# Materialize Madaros compiler in $SRC
cd "$SRC"
export SOUNIO_STDLIB_PATH="$SRC/stdlib"
bash scripts/lib/materialize_madaros_prebuilt.sh > "$WORK/materialize.log" 2>&1 || die materialize
export MADAROS_RAW_BIN="$SRC/bin/madaros-linux-x86_64"
{
  echo "=== souc --version ==="
  ./bin/souc --version 2>&1 || true
  echo "=== souc info ==="
  ./bin/souc info 2>&1 || true
  echo "=== madaros sha256 ==="
  sha256sum bin/madaros-linux-x86_64
} > "$WORK/compiler_info.txt"
rec "r-madaros-$(sha bin/madaros-linux-x86_64 | cut -c1-12)"

# Check & compile Sounio targets on worker node
./bin/souc check stdlib/theorem/lrat_streaming.sio > "$WORK/souc_check_streaming.log" 2>&1 || die check_streaming
./bin/souc check tools/lrat/lrat_stream_check.sio > "$WORK/souc_check_cli.log" 2>&1 || die check_cli
./bin/souc check tools/lrat/l1_baseline_probe.sio > "$WORK/souc_check_l1.log" 2>&1 || die check_l1
./bin/souc check tests/run-pass/lrat_streaming_checker.sio > "$WORK/souc_check_test.log" 2>&1 || die check_test
./bin/souc check tests/run-pass/lrat_chain_imported.sio > "$WORK/souc_check_chain.log" 2>&1 || die check_chain

./bin/souc compile tools/lrat/lrat_stream_check.sio -o "$WORK/bin/lrat_stream_check" > "$WORK/souc_compile_cli.log" 2>&1 || die compile_cli
./bin/souc compile tools/lrat/l1_baseline_probe.sio -o "$WORK/bin/l1_baseline_probe" > "$WORK/souc_compile_l1.log" 2>&1 || die compile_l1
./bin/souc compile tests/run-pass/lrat_streaming_checker.sio -o "$WORK/bin/lrat_unit_test" > "$WORK/souc_compile_test.log" 2>&1 || die compile_test

srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-sounio-unittest" \
  "$WORK/bin/lrat_unit_test" </dev/null > "$WORK/sounio_unittest.out" 2>&1
rc_ut=$?
if [[ $rc_ut -ne 0 ]] || ! grep -Fxq "lrat_streaming_checker: PASS" "$WORK/sounio_unittest.out"; then
  update_worst 1
  rec "r-unittest-FAIL-rc$rc_ut"
else
  rec "r-unittest-PASS"
fi

# Recompile C++23 binaries on worker if g++ -std=c++23 is available; else keep verified t560 static binaries
if command -v g++ >/dev/null 2>&1 && g++ -std=c++23 -x c++ -E /dev/null >/dev/null 2>&1; then
  echo "worker_gxx=$(g++ --version | head -n1)" >> "$WORK/compiler_info.txt"
  g++ -std=c++23 -O3 -Wall -Wextra -Werror -pedantic tools/lrat/gen_adder_miter.cpp -o "$WORK/bin/gen_adder_miter" || die gxx_gen
  g++ -std=c++23 -O3 -Wall -Wextra -Werror -pedantic tools/lrat/lrat_twin.cpp -o "$WORK/bin/lrat_twin" || die gxx_twin
  g++ -std=c++23 -O3 -Wall -Wextra -Werror -pedantic tools/lrat/rusage_exec.cpp -o "$WORK/bin/rusage_exec" || die gxx_ru
  g++ -std=c++23 -O3 -Wall -Wextra -Werror -pedantic tools/lrat/lrat_mutate_harness.cpp -o "$WORK/bin/lrat_mutate_harness" || die gxx_mut
  g++ -std=c++23 -O3 -Wall -Wextra -Werror -pedantic tools/lrat/lrat_scale_report.cpp -o "$WORK/bin/lrat_scale_report" || die gxx_rep
else
  echo "worker_gxx=absent_using_staged_t560_static" >> "$WORK/compiler_info.txt"
fi

(cd "$WORK/bin" && sha256sum -- * | sort -k2) > "$WORK/worker_bins.sha256"

# Run generator selftest
srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-gen-selftest" \
  "$WORK/bin/gen_adder_miter" --selftest </dev/null > "$WORK/gen_selftest.out" 2>&1
rc_gen=$?
update_worst "$rc_gen"

: > "$WORK/rusage.tsv"
printf '# w\tvars\tcnf_clauses\tcnf_bytes\tcnf_sha256\tsolved\tlrat_bytes\tlrat_sha256\n' > "$WORK/widths.tsv"
: > "$WORK/artifacts.sha256"

# Scale sweep w in {4, 8, 12, 16, 24, 32}
solver_timed_out=0
for w in 4 8 12 16 24 32; do
  cnf="$WORK/data/miter_w${w}.cnf"
  lrat="$WORK/data/miter_w${w}.lrat"
  gen_meta=$("$WORK/bin/gen_adder_miter" --width "$w" --out "$cnf")
  vars=$(echo "$gen_meta" | sed -n 's/.*vars=\([0-9]*\).*/\1/p')
  clauses=$(echo "$gen_meta" | sed -n 's/.*clauses=\([0-9]*\).*/\1/p')
  cnf_bytes=$(stat -c%s "$cnf")
  cnf_sha=$(sha "$cnf")
  printf '%s  miter_w%s.cnf\n' "$cnf_sha" "$w" >> "$WORK/artifacts.sha256"

  # L1: unmodified stdlib/theorem/lrat.sio capacity failure probe on w=4
  if [[ "$w" == "4" ]]; then
    srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-l1-w4-baseline" \
      "$WORK/bin/l1_baseline_probe" "$cnf" </dev/null > "$WORK/l1_w4_baseline.out" 2>&1
    rc_l1=$?
    if [[ "$rc_l1" -eq 1 ]] && grep -q '^L1_CAPACITY_FAILURE$' "$WORK/l1_w4_baseline.out"; then
      rec "r-l1-w4-capfail-ok"
    else
      rec "r-l1-w4-UNEXPECTED-rc$rc_l1"
      update_worst 1
    fi
  fi

  if [[ "$solver_timed_out" -eq 1 ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t0\t0\tSKIPPED\n' "$w" "$vars" "$clauses" "$cnf_bytes" "$cnf_sha" >> "$WORK/widths.tsv"
    rec "r-solve-w${w}-skipped"
    continue
  fi

  srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-solve-w${w}" \
    "$WORK/bin/rusage_exec" "solve_w${w}" "$WORK/rusage.tsv" \
    --stdout "$WORK/cadical_w${w}.log" --stderr "$WORK/cadical_w${w}.err" \
    -- timeout -k 15s 7200s "$WORK/bin/cadical" --lrat=true --binary=false "$cnf" "$lrat" </dev/null
  rc_solve=$?

  if [[ "$rc_solve" -eq 124 ]]; then
    solver_timed_out=1
    printf '%s\t%s\t%s\t%s\t%s\t0\t0\tTIMEOUT_2H\n' "$w" "$vars" "$clauses" "$cnf_bytes" "$cnf_sha" >> "$WORK/widths.tsv"
    rec "r-solve-w${w}-timeout2h"
    continue
  elif [[ "$rc_solve" -ne 20 ]]; then
    printf '%s\t%s\t%s\t%s\t%s\t0\t0\tERR_RC_%s\n' "$w" "$vars" "$clauses" "$cnf_bytes" "$cnf_sha" "$rc_solve" >> "$WORK/widths.tsv"
    rec "r-solve-w${w}-err-rc${rc_solve}"
    update_worst 1
    continue
  fi

  lrat_bytes=$(stat -c%s "$lrat")
  lrat_sha=$(sha "$lrat")
  printf '%s  miter_w%s.lrat\n' "$lrat_sha" "$w" >> "$WORK/artifacts.sha256"
  printf '%s\t%s\t%s\t%s\t%s\t1\t%s\t%s\n' "$w" "$vars" "$clauses" "$cnf_bytes" "$cnf_sha" "$lrat_bytes" "$lrat_sha" >> "$WORK/widths.tsv"

  # Sounio streaming checker
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-sounio-w${w}" \
    "$WORK/bin/rusage_exec" "sounio_w${w}" "$WORK/rusage.tsv" \
    --stdout "$WORK/sounio_w${w}.out" --stderr "$WORK/sounio_w${w}.err" \
    -- "$WORK/bin/lrat_stream_check" "$cnf" "$lrat" </dev/null
  rc_sio=$?

  # C++23 twin
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-twin-w${w}" \
    "$WORK/bin/rusage_exec" "twin_w${w}" "$WORK/rusage.tsv" \
    --stdout "$WORK/twin_w${w}.out" --stderr "$WORK/twin_w${w}.err" \
    -- "$WORK/bin/lrat_twin" "$cnf" "$lrat" </dev/null
  rc_twin=$?

  # Optional 3rd checker: cake_lpr
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-cakelpr-w${w}" \
    "$WORK/bin/rusage_exec" "cakelpr_w${w}" "$WORK/rusage.tsv" \
    --stdout "$WORK/cakelpr_w${w}.out" --stderr "$WORK/cakelpr_w${w}.err" \
    -- "$WORK/bin/cake_lpr" --CML_HEAP_SIZE=8192 --CML_STACK_SIZE=1024 "$cnf" "$lrat" </dev/null
  rc_cake=$?

  sv=$(head -n1 "$WORK/sounio_w${w}.out" 2>/dev/null || echo MISSING)
  tv=$(head -n1 "$WORK/twin_w${w}.out" 2>/dev/null || echo MISSING)
  cv=$(head -n1 "$WORK/cakelpr_w${w}.out" 2>/dev/null || echo MISSING)

  if [[ "$rc_sio" -ne 0 || "$rc_twin" -ne 0 || "$sv" != "VERIFIED" || "$tv" != "VERIFIED" ]]; then
    cp -f "$cnf" "$OUT/anomalies/valid_w${w}.cnf"
    cp -f "$lrat" "$OUT/anomalies/valid_w${w}.lrat"
    printf 'w=%s rc_sio=%s sv=%s rc_twin=%s tv=%s rc_cake=%s cv=%s\n' \
      "$w" "$rc_sio" "$sv" "$rc_twin" "$tv" "$rc_cake" "$cv" > "$OUT/anomalies/valid_w${w}.txt"
    update_worst 1
  fi
  rec "r-w${w}-s${rc_sio}-t${rc_twin}-c${rc_cake}"
done

# L2: 1,200 seeded differential mutations (200 per category across w=4 and w=8)
if [[ -s "$WORK/data/miter_w4.lrat" && -s "$WORK/data/miter_w8.lrat" ]]; then
  srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-l2-mutations" \
    "$WORK/bin/lrat_mutate_harness" \
    --seed 20261207 --per-kind 200 \
    --sounio "$WORK/bin/lrat_stream_check" \
    --twin "$WORK/bin/lrat_twin" \
    --cnf4 "$WORK/data/miter_w4.cnf" --lrat4 "$WORK/data/miter_w4.lrat" \
    --cnf8 "$WORK/data/miter_w8.cnf" --lrat8 "$WORK/data/miter_w8.lrat" \
    --out-tsv "$WORK/mutations.tsv" \
    --anomaly-dir "$OUT/anomalies" </dev/null > "$WORK/l2_summary.txt" 2>&1
  rc_mut=$?
  update_worst "$rc_mut"
  anom_n=$(sed -n 's/^L2_ANOMALIES=\([0-9]*\)$/\1/p' "$WORK/l2_summary.txt" | head -n1)
  rec "r-l2-rc${rc_mut}-anom${anom_n:-unknown}"
else
  rec "r-l2-missing-inputs"
  update_worst 1
fi

# L3-L6: Statistical scaling report
srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="r-scale-report" \
  "$WORK/bin/lrat_scale_report" "$WORK" "$WORK/rusage.tsv" "$WORK/widths.tsv" "$WORK/scale_report.md" </dev/null
rc_rep=$?
update_worst "$rc_rep"

echo "utc_end=$(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$WORK/allocation.txt"
rec "r-final-rc${worst_rc}"
exit "$worst_rc"
__CA_BUNDLE__