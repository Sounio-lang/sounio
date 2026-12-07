#!/usr/bin/env bash
#SBATCH --job-name=p1-lean-agy
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=normal
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=64
#SBATCH --mem=92G
#SBATCH --time=12:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/orangefs/training/claude/p1-agy/slurm-%j.log
#
# BRIEF P1 (PQC line 10): profile of the Sounio Lean corpus under independent kernels (k1, k2, k3).
# Target commit (origin/main): 6922263a096ff4387ee83646c3ed2e825e51c9fc
# Toolchain: leanprover/lean4:v4.33.0 (d8b18978322de05a8f3dba51ef03cf5461676c17, Release)
#   Staged at /orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux (tree manifest sha256: 411d83bd26672f2831064e294f000982d976c506247e6ee83e11f3e089414464).
# Tool pinning (built on t560, staged at /orangefs/training/claude/p1-agy/bin):
#   lean4export: https://github.com/leanprover/lean4export.git @ v4.33.0 (15f6055e299ad5b89345e533cc2192f4cc00f659)
#   nanoda (k2): https://github.com/ammkrn/nanoda_lib.git @ master (7aa17cf6d5aca6a298db935f5a317076db2d1e25, v0.4.33)
#   lean4lean (k3): https://github.com/digama0/lean4lean.git @ arena-v4.33.0 (f38a4509971938efcad3474120b64c9b54dcde88)
#   k1 official replay: Lean v4.33.0 Lean.Environment.replay via Export.Parse (p1_k1_replay) + $LEAN/bin/leanchecker
#
# Prediction (registered BEFORE any export or check in claude/research/2026-12-05-p1-lean-profile-prediction-agy.md,
# sha256 7fd76017b09621c3bc8cc839315c04dff69cb9fbbe633816b67803816252c59d):
# Model:
#   - 3 Lake packages under formal/: formal/ (5 lean_libs, v4.33.0), formal/lean4/ (171 lean_libs, v4.33.0),
#     formal/omega_mathlib/ (1 lean_lib OmegaMathlib, pinned to v4.29.0-rc2 + unpinned mathlib4, no lake-manifest.json;
#     predicted toolchain-incompatible offline under v4.33.0).
#   - 5 modules in formal/ (Bootstrap.SporosCheckDiff, Bootstrap.TMRBurstCheck, Sporos.AsmMain, Sporos.Examples,
#     Sporos.Main) define top-level _root_.main, requiring conflict-free export shards.
#   - Elaboration of BootstrapSporosStage1 (~38-39 min, ~45.2 GiB) dominates elaboration; pure kernel replay
#     is dominated by BootstrapSeeds (`decide +kernel` over 34x256 states and 48-bit Nat literals) and costs
#     much less wall time (<10-15 min per kernel) and memory (<20 GiB RSS) than elaboration.
# P1.1: Every exported declaration accepted by k1, k2, k3, zero disagreements; any disagreement (including
#       lean4lean default FuelConfig deterministicTimeout) is logged as an ANOMALY with declaration name first.
# P1.2: Axiom closure of SporosX1.stage1_oracle_exists_target, SporosX1.stage1_final_target,
#       SporosX1.stage1_final_exit2_target, Sporos.Labels.labels_sound, Sporos.Labels.measured_sound is
#       exactly [propext, Classical.choice, Quot.sound] in all three (k1, k2, k3).
# P1.3: k3 wall within 1.2x-2x of k1; k2 wall within 0.5x-2x of k1 (single-threaded serial replay on identical shards).
# P1.4: Peak memory (MaxRSS) of every check <= 96 GiB.
# P1.5: Nat literal acceleration is required: disabling it makes at least one seed proof exceed the time limit
#       (nanoda nat_extension=false rejects natVal at parse time; lean4lean without reduceNat exceeds 120s
#       on seed proofs); record exact declaration names.

set -uo pipefail

HEAD_FULL="6922263a096ff4387ee83646c3ed2e825e51c9fc"
LEAN_SRC="/orangefs/training/claude/n01-lean-4.33.0/lean-4.33.0-linux"
LEAN_TREE_DIGEST="411d83bd26672f2831064e294f000982d976c506247e6ee83e11f3e089414464"
STAGE="/orangefs/training/claude/p1-agy"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/p1-agy-$JOB"
OUT="$STAGE/out-$JOB"
BUNDLE="$STAGE/sounio-$HEAD_FULL.bundle"

rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true; }
tag() { echo "$*" | tr -c 'A-Za-z0-9_.:=+-' '_' | cut -c1-110; }
sha() { [[ -s "$1" ]] && sha256sum "$1" | cut -c1-64 || echo none; }

publish() {
  mkdir -p "$OUT" "$STAGE/results"
  cp -f "$WORK"/*.log "$WORK"/*.txt "$WORK"/*.tsv "$WORK"/*.metrics "$OUT"/ 2>/dev/null || true
  cp -f "$WORK"/*.txt "$WORK"/*.tsv "$WORK"/*.metrics "$STAGE/results"/ 2>/dev/null || true
  if [[ -f "$WORK/anomalies.log" ]]; then
    cp -f "$WORK/anomalies.log" "$OUT"/
    cp -f "$WORK/anomalies.log" "$STAGE/results"/
  fi
  true
}

die() {
  echo "FATAL: $*" >&2
  rec "r-abort-$(tag "$*")"
  publish
  exit 2
}

mkdir -p "$WORK/home" "$WORK/bin" "$WORK/export" "$WORK/p1_2" "$WORK/p1_5" "$WORK/cones" "$WORK/part" || die mkdir
trap 'publish' EXIT TERM INT
export HOME="$WORK/home"
export XDG_CACHE_HOME="$WORK/home/.cache"

rec "r-node-$(tag "$(hostname)")-cpus$(nproc)"

# Stage Lean toolchain and pinned binaries into node-local scratch
cp -a "$LEAN_SRC" "$WORK/lean" || die leancopy
( cd "$WORK/lean" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum ) > "$WORK/lean_tree.txt"
[[ "$(sha "$WORK/lean_tree.txt")" == "$LEAN_TREE_DIGEST" ]] || die "lean_tree_digest=$(sha "$WORK/lean_tree.txt")"

cp -f "$STAGE/bin/"* "$WORK/bin/" || die bincopy
chmod 755 "$WORK/bin/"*
( cd "$WORK/bin" && sha256sum -c <(grep -v '  /' "$STAGE/binaries.sha256") ) > "$WORK/bin_verify.log" 2>&1 || die binsha

export PATH="$WORK/bin:$WORK/lean/bin:$PATH"
export LD_LIBRARY_PATH="$WORK/lean/lib/lean:$WORK/lean/lib:${LD_LIBRARY_PATH:-}"
rec "r-toolchain-$(tag "$(lean --version)")"

# Checkout exact origin/main commit from staged bundle
SRC="$WORK/src"
git clone -q "$BUNDLE" "$SRC" || die clone
git -C "$SRC" -c advice.detachedHead=false checkout -q --detach "$HEAD_FULL" || die checkout
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$HEAD_FULL" ]] || die head_mismatch
rec "r-commit-${HEAD_FULL:0:12}-pin-$(tag "$(cat "$SRC/formal/lean-toolchain")")"

worst_rc=0
update_worst() {
  local rc="$1"
  if [[ "$rc" -ne 0 && "$worst_rc" -eq 0 ]]; then
    worst_rc="$rc"
  elif [[ "$rc" -gt "$worst_rc" ]]; then
    worst_rc="$rc"
  fi
}

echo "=== Phase A: Elaborate all Lean libraries under formal/ ==="
# Probe formal/omega_mathlib (pinned to v4.29.0-rc2 + unpinned mathlib4, no manifest)
{
  echo "omega_mathlib lean-toolchain: $(cat "$SRC/formal/omega_mathlib/lean-toolchain")"
  echo "omega_mathlib manifest exists: $( [[ -f "$SRC/formal/omega_mathlib/lake-manifest.json" ]] && echo yes || echo no )"
  ( cd "$SRC/formal/omega_mathlib" && lake build )
} > "$WORK/omega_mathlib_probe.log" 2>&1
omega_rc=$?
echo "omega_mathlib_probe_rc=$omega_rc"
rec "r-p1-omega_mathlib-rc${omega_rc}"

# Elaborate formal/ (5 lean_libs) and formal/lean4/ (171 lean_libs)
cat > "$WORK/run_elab.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
SRC="$1"
WORK="$2"

echo "--- Building formal/ Part 1 (Sounio, Bootstrap, BootstrapSeeds, BootstrapSporosVm) + formal/lean4/ concurrently ---"
(
  cd "$SRC/formal" &&
  echo "[formal] lake build Sounio Bootstrap BootstrapSeeds BootstrapSporosVm" &&
  lake build Sounio Bootstrap BootstrapSeeds BootstrapSporosVm
) > "$WORK/elab_formal.log" 2>&1 &
pid_f1=$!

(
  awk '/^[[:space:]]*lean_lib[[:space:]]+/ { n=$2; gsub(/[«»]/,"",n); print n }' "$SRC/formal/lean4/lakefile.lean" > "$WORK/lean4_libs.txt"
  awk '
    /@\[default_target\]/ { def=1; next }
    /^[[:space:]]*lean_lib[[:space:]]+/ {
      n=$2; gsub(/[«»]/,"",n)
      if (!def) print n
      def=0; next
    }
    /^[[:space:]]*$/ || /^[[:space:]]*--/ { next }
    { def=0 }
  ' "$SRC/formal/lean4/lakefile.lean" > "$WORK/lean4_nondefault_libs.txt"
  echo "lean4_lib_count=$(wc -l < "$WORK/lean4_libs.txt") nondefault=$(wc -l < "$WORK/lean4_nondefault_libs.txt")"

  ( cd "$SRC/formal/lean4" &&
    echo "[formal/lean4] lake build (default targets)" &&
    lake build
  ) > "$WORK/elab_lean4.log" 2>&1 || exit $?

  ( cd "$SRC/formal/lean4" &&
    echo "[formal/lean4] best-effort parallel build of non-default targets" &&
    xargs lake build < "$WORK/lean4_nondefault_libs.txt" || true
  ) >> "$WORK/elab_lean4.log" 2>&1

  echo -e "lib\trc\tsource_exists\treason" > "$WORK/lean4_nondefault_status.tsv"
  nondef_ok=0
  nondef_fail=0
  while read -r lib; do
    [[ -z "$lib" ]] && continue
    src_exists="no"
    [[ -f "$SRC/formal/lean4/${lib}.lean" || -d "$SRC/formal/lean4/${lib}" ]] && src_exists="yes"
    if ( cd "$SRC/formal/lean4" && lake build "$lib" < /dev/null > "$WORK/nondef_${lib}.log" 2>&1 ); then
      nondef_ok=$((nondef_ok + 1))
      echo -e "${lib}\t0\t${src_exists}\tok" >> "$WORK/lean4_nondefault_status.tsv"
    else
      lrc=$?
      nondef_fail=$((nondef_fail + 1))
      rm -f "$SRC/formal/lean4/.lake/build/lib/lean/${lib}.olean"
      err_line=$(grep -m1 '^error:' "$WORK/nondef_${lib}.log" | tr '\t\n' '  ' | cut -c1-160)
      [[ -z "$err_line" ]] && err_line="exit_${lrc}"
      echo -e "${lib}\t${lrc}\t${src_exists}\t${err_line}" >> "$WORK/lean4_nondefault_status.tsv"
    fi
    rm -f "$WORK/nondef_${lib}.log"
  done < "$WORK/lean4_nondefault_libs.txt"
  echo "lean4_nondefault_summary: ok=$nondef_ok fail=$nondef_fail" >> "$WORK/elab_lean4.log"
  exit 0
) &
pid_l4=$!

wait "$pid_f1"; rc_f1=$?
wait "$pid_l4"; rc_l4=$?
echo "elab_formal_part1_rc=$rc_f1 elab_lean4_rc=$rc_l4"
if [[ $rc_f1 -ne 0 ]]; then tail -n 50 "$WORK/elab_formal.log" >&2; exit $rc_f1; fi
if [[ $rc_l4 -ne 0 ]]; then tail -n 50 "$WORK/elab_lean4.log" >&2; exit $rc_l4; fi

echo "--- Building formal/ Part 2 (BootstrapSporosStage1) ---"
( cd "$SRC/formal" &&
  for target in \
    Bootstrap.SporosX1Image \
    Bootstrap.SporosX1FinalDefs \
    Bootstrap.SporosX1FinalLoader \
    Bootstrap.SporosX1FinalParser \
    Bootstrap.SporosX1FinalRefuse \
    Bootstrap.SporosX1FinalChkRefuse \
    Bootstrap.SporosX1FinalWalkRefuse \
    Bootstrap.SporosX1FinalCompose \
    Bootstrap.SporosX1Final \
    BootstrapSporosStage1; do
    echo "[formal] lake build $target"
    lake build "$target" || exit $?
  done
) >> "$WORK/elab_formal.log" 2>&1
rc_s1=$?
echo "elab_stage1_rc=$rc_s1"
if [[ $rc_s1 -ne 0 ]]; then tail -n 50 "$WORK/elab_formal.log" >&2; exit $rc_s1; fi
cat "$WORK/lean4_nondefault_status.tsv"
exit 0
EOF
chmod 755 "$WORK/run_elab.sh"

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-64}" --mem=0 --job-name=p1-exec-elab \
  "$WORK/bin/p1_rusage" "$WORK/elab.metrics" "$WORK/run_elab.sh" "$SRC" "$WORK" < /dev/null > "$WORK/elab_step.log" 2>&1
source "$WORK/elab.metrics"
echo "elab metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
rec "r-p1-elab-rc${RC}-s${SEC}-rss${RSS_KIB}"
if [[ -f "$WORK/lean4_nondefault_status.tsv" ]]; then
  rec "r-p1-lean4_nondef-$(awk -F'\t' 'NR>1{if($2==0)ok++;else fail++} END{printf "ok%d-fail%d",ok+0,fail+0}' "$WORK/lean4_nondefault_status.tsv")"
fi
update_worst "$RC"
if [[ "$RC" -ne 0 ]]; then
  cat "$WORK/elab_step.log" >&2
  die "elab_failed_rc_$RC"
fi
publish

echo "=== Phase B: Partition modules and export declarations ==="
( cd "$SRC/formal/.lake/build/lib/lean" && find . -name '*.olean' | sed 's|^\./||; s|\.olean$||; s|/|.|g' ) > "$WORK/all_mods.txt"
( cd "$SRC/formal/lean4/.lake/build/lib/lean" && find . -name '*.olean' | sed 's|^\./||; s|\.olean$||; s|/|.|g' ) >> "$WORK/all_mods.txt"
LC_ALL=C sort -u "$WORK/all_mods.txt" -o "$WORK/all_mods.txt"
echo "total_olean_modules=$(wc -l < "$WORK/all_mods.txt")"

export LEAN_PATH="$SRC/formal/.lake/build/lib/lean:$SRC/formal/lean4/.lake/build/lib/lean"
"$WORK/bin/p1_partition_modules" "$WORK/part" "$WORK/all_mods.txt" | tee "$WORK/partition.log"

cat > "$WORK/run_export.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
WORK="$1"
b0_mods=$(tr '\n' ' ' < "$WORK/part/batch_0.mods")
echo "[export] shard0 from batch_0 ($(wc -l < "$WORK/part/batch_0.mods") modules)"
lean4export $b0_mods > "$WORK/export/corpus_shard0.ndjson" || exit $?
for bf in "$WORK/part"/batch_*.mods; do
  base=$(basename "$bf" .mods)
  [[ "$base" == "batch_0" ]] && continue
  idx="${base#batch_}"
  mods=$(tr '\n' ' ' < "$bf")
  consts=$(tr '\n' ' ' < "$WORK/part/batch_${idx}.consts")
  echo "[export] shard${idx} from $mods"
  if [[ -n "$consts" ]]; then
    lean4export $mods -- $consts > "$WORK/export/corpus_shard${idx}.ndjson" || exit $?
  else
    lean4export $mods > "$WORK/export/corpus_shard${idx}.ndjson" || exit $?
  fi
done
exit 0
EOF
chmod 755 "$WORK/run_export.sh"

srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name=p1-exec-export \
  "$WORK/bin/p1_rusage" "$WORK/export.metrics" "$WORK/run_export.sh" "$WORK" < /dev/null > "$WORK/export_step.log" 2>&1
source "$WORK/export.metrics"
echo "export metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
rec "r-p1-export-rc${RC}-s${SEC}-rss${RSS_KIB}"
update_worst "$RC"
[[ "$RC" -eq 0 ]] || { cat "$WORK/export_step.log" >&2; die "export_failed_rc_$RC"; }

# Check partial/unsafe presence and compute export sha256 + sizes
{
  for f in "$WORK/export"/corpus_shard*.ndjson; do
    bn=$(basename "$f")
    bytes=$(wc -c < "$f")
    lines=$(wc -l < "$f")
    part_cnt=$(grep -c '"safety":"partial"' "$f" || true)
    uns_cnt=$(grep -c '"safety":"unsafe"' "$f" || true)
    h=$(sha "$f")
    echo -e "$bn\t$bytes\t$lines\tpartial=$part_cnt\tunsafe=$uns_cnt\t$h"
  done
} > "$WORK/export_manifest.tsv"
cat "$WORK/export_manifest.tsv"

mkdir -p "$STAGE/export"
cp -f "$WORK/export"/corpus_shard*.ndjson "$STAGE/export/"
cp -f "$WORK/export_manifest.tsv" "$STAGE/export/export_manifest.tsv"
( cd "$STAGE/export" && sha256sum corpus_shard*.ndjson > "$STAGE/export/export.sha256" )
publish

echo "=== Phase C: Kernel replay checks (k1, k2, k3) & concurrent export profiling ==="
: > "$WORK/anomalies.log"

# k1 supplementary: leanchecker over .olean roots (concurrent across allocated CPUs)
srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-64}" --mem=0 --job-name=p1-exec-k1olean \
  "$WORK/bin/p1_rusage" "$WORK/k1olean.metrics" bash -c '
    set -uo pipefail
    b0=$(tr "\n" " " < "$1/batch_0.mods")
    leanchecker $b0 || exit $?
    for bf in "$1"/batch_*.mods; do
      [[ "$(basename "$bf")" == "batch_0.mods" ]] && continue
      bm=$(tr "\n" " " < "$bf")
      leanchecker $bm || exit $?
    done
  ' _ "$WORK/part" < /dev/null > "$WORK/k1olean.log" 2>&1
source "$WORK/k1olean.metrics"
echo "k1olean metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
rec "r-p1-k1olean-rc${RC}-s${SEC}-rss${RSS_KIB}"

cat > "$WORK/nanoda_t1.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": true,
  "string_extension": true,
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": true,
  "num_threads": 1,
  "stack_size_bytes": 268435456,
  "print_success_message": true,
  "print_axioms": false
}
EOF

cat > "$WORK/nanoda_t4.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": true,
  "string_extension": true,
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": true,
  "num_threads": 4,
  "stack_size_bytes": 268435456,
  "print_success_message": true,
  "print_axioms": false
}
EOF

cat > "$WORK/run_kernels.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
WORK="$1"

# 1. k1 serial official kernel replay
"$WORK/bin/p1_rusage" "$WORK/k1.metrics" bash -c '
  set -uo pipefail
  for f in "$1"/corpus_shard*.ndjson; do
    echo "[k1] $f"
    p1_k1_replay "$f" || exit $?
  done
' _ "$WORK/export" < /dev/null > "$WORK/k1.log" 2>&1 &
pid_k1=$!

# 2. k2 serial nanoda (num_threads=1)
"$WORK/bin/p1_rusage" "$WORK/k2.metrics" bash -c '
  set -uo pipefail
  for f in "$1"/corpus_shard*.ndjson; do
    echo "[k2] $f"
    nanoda_bin "$2" < "$f" || exit $?
  done
' _ "$WORK/export" "$WORK/nanoda_t1.json" < /dev/null > "$WORK/k2.log" 2>&1 &
pid_k2=$!

# 3. k3 serial lean4lean (default FuelConfig + diagnostic raised-fuel fallback on failure)
(
  "$WORK/bin/p1_rusage" "$WORK/k3.metrics" bash -c '
    set -uo pipefail
    for f in "$1"/corpus_shard*.ndjson; do
      echo "[k3] $f"
      lean4lean --import "$f" || exit $?
    done
  ' _ "$WORK/export" < /dev/null > "$WORK/k3.log" 2>&1
  rc3=$?
  if [[ "$rc3" -ne 0 ]]; then
    flags="--config:whnf=10000000 --config:whnfEager=100000000 --config:recDepth=500000 --config:lazyDelta=100000"
    "$WORK/bin/p1_rusage" "$WORK/k3diag.metrics" bash -c '
      set -uo pipefail
      for f in "$1"/corpus_shard*.ndjson; do
        lean4lean $2 --import "$f" || exit $?
      done
    ' _ "$WORK/export" "$flags" < /dev/null > "$WORK/k3diag.log" 2>&1 || true
  fi
) &
pid_k3=$!

# 4. k1 per-declaration profiler
"$WORK/bin/p1_rusage" "$WORK/k1prof.metrics" p1_k1_replay --profile "$WORK/k1_decl_times.tsv" "$WORK/export"/corpus_shard*.ndjson < /dev/null > "$WORK/k1prof.log" 2>&1 &
pid_k1p=$!

# 5. k3 per-declaration profiler (with raised-fuel fallback if default fails)
(
  if ! "$WORK/bin/p1_rusage" "$WORK/k3prof.metrics" p1_k3_profile --profile "$WORK/k3_decl_times.tsv" "$WORK/export"/corpus_shard*.ndjson < /dev/null > "$WORK/k3prof.log" 2>&1; then
    flags="--config:whnf=10000000 --config:whnfEager=100000000 --config:recDepth=500000 --config:lazyDelta=100000"
    "$WORK/bin/p1_rusage" "$WORK/k3prof.metrics" p1_k3_profile --profile "$WORK/k3_decl_times.tsv" $flags "$WORK/export"/corpus_shard*.ndjson < /dev/null > "$WORK/k3prof.log" 2>&1 || true
  fi
) &
pid_k3p=$!

# 6 & 7. Static export requirement summaries
p1_profile_export --summary "$WORK/part/corpus_defined_consts.txt" "$WORK/export"/corpus_shard*.ndjson < /dev/null > "$WORK/profile_summary.txt" 2>"$WORK/profile_summary.err" &
pid_p1=$!
p1_profile_export --summary "$WORK/part/corpus_user_consts.txt" "$WORK/export"/corpus_shard*.ndjson < /dev/null > "$WORK/profile_summary_user.txt" 2>"$WORK/profile_summary_user.err" &
pid_p2=$!

wait "$pid_k1" "$pid_k2" "$pid_k3" "$pid_k1p" "$pid_k3p" "$pid_p1" "$pid_p2"
exit 0
EOF
chmod 755 "$WORK/run_kernels.sh"

srun --ntasks=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-64}" --mem=0 --job-name=p1-exec-kernels \
  "$WORK/bin/p1_rusage" "$WORK/kernels.metrics" "$WORK/run_kernels.sh" "$WORK" < /dev/null > "$WORK/kernels_step.log" 2>&1

source "$WORK/k1.metrics"
echo "k1 metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
cat "$WORK/k1.log"
rec "r-p1-k1-rc${RC}-s${SEC}-rss${RSS_KIB}"
update_worst "$RC"
if [[ "$RC" -ne 0 ]]; then
  echo "ANOMALY k1 rc=$RC: $(tail -n 20 "$WORK/k1.log")" >> "$WORK/anomalies.log"
fi

source "$WORK/k2.metrics"
echo "k2 metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
cat "$WORK/k2.log"
rec "r-p1-k2-rc${RC}-s${SEC}-rss${RSS_KIB}"
update_worst "$RC"
if [[ "$RC" -ne 0 ]]; then
  echo "ANOMALY k2 rc=$RC: $(tail -n 20 "$WORK/k2.log")" >> "$WORK/anomalies.log"
fi

source "$WORK/k3.metrics"
k3_default_rc="$RC"
echo "k3 metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
cat "$WORK/k3.log"
rec "r-p1-k3-rc${RC}-s${SEC}-rss${RSS_KIB}"
update_worst "$RC"

k3_fuel_flags=""
if [[ "$k3_default_rc" -ne 0 ]]; then
  echo "ANOMALY k3_default rc=$k3_default_rc: $(tail -n 20 "$WORK/k3.log")" >> "$WORK/anomalies.log"
  rec "r-p1-k3-anomaly-rc${k3_default_rc}"
  if [[ -f "$WORK/k3diag.metrics" ]]; then
    source "$WORK/k3diag.metrics"
    echo "k3diag metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
    cat "$WORK/k3diag.log"
    rec "r-p1-k3diag-rc${RC}-s${SEC}-rss${RSS_KIB}"
    if [[ "$RC" -eq 0 ]]; then
      k3_fuel_flags="--config:whnf=10000000 --config:whnfEager=100000000 --config:recDepth=500000 --config:lazyDelta=100000"
    fi
  fi
fi

# k2 multi-thread (num_threads=4, Arena parity config)
srun --ntasks=1 --cpus-per-task=4 --mem=0 --job-name=p1-exec-k2t4 \
  "$WORK/bin/p1_rusage" "$WORK/k2t4.metrics" bash -c '
    set -uo pipefail
    for f in "$1"/corpus_shard*.ndjson; do
      nanoda_bin "$2" < "$f" || exit $?
    done
  ' _ "$WORK/export" "$WORK/nanoda_t4.json" < /dev/null > "$WORK/k2t4.log" 2>&1
source "$WORK/k2t4.metrics"
echo "k2t4 metrics: RC=$RC SEC=$SEC MILLIS=$MILLIS RSS_KIB=$RSS_KIB"
rec "r-p1-k2t4-rc${RC}-s${SEC}-rss${RSS_KIB}"
publish

echo "=== Phase D: P1.2 Axiom closure in k1, k2, k3 ==="
P12_TARGETS=(
  "Bootstrap.SporosX1Final|SporosX1.stage1_oracle_exists_target|stage1_oracle_exists_target"
  "Bootstrap.SporosX1Final|SporosX1.stage1_final_target|stage1_final_target"
  "Bootstrap.SporosX1Final|SporosX1.stage1_final_exit2_target|stage1_final_exit2_target"
  "Sporos.LabelsSound|Sporos.Labels.labels_sound|labels_sound"
  "Sporos.LabelsSound|Sporos.Labels.measured_sound|measured_sound"
)

echo -e "theorem\tk1_axioms\tk3_axioms\tk2_std3_rc\tk2_no_propext_rc\tk2_no_choice_rc\tk2_no_quot_rc\tlean_print_axioms" > "$WORK/p1_2_axioms.tsv"

cat > "$WORK/k2_std3.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": true,
  "string_extension": true,
  "permitted_axioms": ["propext", "Classical.choice", "Quot.sound"],
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": false,
  "num_threads": 1,
  "stack_size_bytes": 268435456,
  "print_success_message": true,
  "print_axioms": true
}
EOF
cat > "$WORK/k2_no_propext.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": true,
  "string_extension": true,
  "permitted_axioms": ["Classical.choice", "Quot.sound"],
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": false,
  "num_threads": 1,
  "stack_size_bytes": 268435456,
  "print_success_message": true,
  "print_axioms": true
}
EOF
cat > "$WORK/k2_no_choice.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": true,
  "string_extension": true,
  "permitted_axioms": ["propext", "Quot.sound"],
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": false,
  "num_threads": 1,
  "stack_size_bytes": 268435456,
  "print_success_message": true,
  "print_axioms": true
}
EOF
cat > "$WORK/k2_no_quot.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": true,
  "string_extension": true,
  "permitted_axioms": ["propext", "Classical.choice"],
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": false,
  "num_threads": 1,
  "stack_size_bytes": 268435456,
  "print_success_message": true,
  "print_axioms": true
}
EOF

for entry in "${P12_TARGETS[@]}"; do
  IFS='|' read -r mod thm short <<< "$entry"
  nd="$WORK/p1_2/${short}.ndjson"
  lean4export "$mod" -- "$thm" > "$nd" || die "p1_2_export_$short"

  k1_ax=$(p1_k1_replay --axioms "$nd" "$thm" | awk -F'\t' '{print $2}')
  k3_ax=$(p1_k3_profile --axioms $k3_fuel_flags "$nd" "$thm" | awk -F'\t' '{print $2}')

  nanoda_bin "$WORK/k2_std3.json" < "$nd" > "$WORK/p1_2/${short}_k2_std3.log" 2>&1; k2_std3_rc=$?
  nanoda_bin "$WORK/k2_no_propext.json" < "$nd" > "$WORK/p1_2/${short}_k2_np.log" 2>&1; k2_np_rc=$?
  nanoda_bin "$WORK/k2_no_choice.json" < "$nd" > "$WORK/p1_2/${short}_k2_nc.log" 2>&1; k2_nc_rc=$?
  nanoda_bin "$WORK/k2_no_quot.json" < "$nd" > "$WORK/p1_2/${short}_k2_nq.log" 2>&1; k2_nq_rc=$?

  printf 'import %s\n#print axioms %s\n' "$mod" "$thm" > "$WORK/p1_2/${short}_ax.lean"
  lean_ax=$(( cd "$SRC/formal" && lake env lean "$WORK/p1_2/${short}_ax.lean" 2>&1 ) | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g')

  echo -e "${thm}\t${k1_ax}\t${k3_ax}\t${k2_std3_rc}\t${k2_np_rc}\t${k2_nc_rc}\t${k2_nq_rc}\t${lean_ax}" >> "$WORK/p1_2_axioms.tsv"
done
cat "$WORK/p1_2_axioms.tsv"
rec "r-p1-p1_2-done"
publish

echo "=== Phase E: P1.5 Nat literal acceleration ablation ==="
P15_TARGETS=(
  "Bootstrap.SeedA|X86Min.SeedA.load_eq|seedA_load_eq"
  "Bootstrap.SeedA|X86Min.SeedA.iter_false_none|seedA_iter_false_none"
  "Bootstrap.SeedB|X86Min.SeedB.load_eq|seedB_load_eq"
  "Bootstrap.SeedB|X86Min.SeedB.iter_false_0|seedB_iter_false_0"
)

cat > "$WORK/k2_nonat.json" <<'EOF'
{
  "use_stdin": true,
  "nat_extension": false,
  "string_extension": true,
  "unpermitted_axiom_hard_error": false,
  "unsafe_permit_all_axioms": true,
  "num_threads": 1,
  "stack_size_bytes": 268435456
}
EOF

echo -e "theorem\tk2_nonat_rc\tk2_nonat_msg\tk3_nat_rc\tk3_nat_ms\tk3_nonat_rc\tk3_nonat_ms\tk3_nonat_msg" > "$WORK/p1_5_nonat.tsv"
p15_timed_out=0
for entry in "${P15_TARGETS[@]}"; do
  IFS='|' read -r mod thm short <<< "$entry"
  nd="$WORK/p1_5/${short}.ndjson"
  lean4export "$mod" -- "$thm" > "$nd" || die "p1_5_export_$short"

  nanoda_bin "$WORK/k2_nonat.json" < "$nd" > "$WORK/p1_5/${short}_k2_nonat.log" 2>&1
  k2_nonat_rc=$?
  k2_nonat_msg=$(head -n 2 "$WORK/p1_5/${short}_k2_nonat.log" | tr '\n' ' ' | cut -c1-120)

  "$WORK/bin/p1_rusage" "$WORK/p1_5/${short}_k3nat.m" lean4lean --import "$nd" > "$WORK/p1_5/${short}_k3nat.log" 2>&1
  k3_nat_rc=$(awk -F= '/^RC=/{print $2}' "$WORK/p1_5/${short}_k3nat.m")
  k3_nat_ms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/p1_5/${short}_k3nat.m")

  "$WORK/bin/p1_rusage" "$WORK/p1_5/${short}_k3nonat.m" timeout 120s \
    p1_k3_nonat --config:whnf=1000000000 --config:whnfEager=1000000000 --config:recDepth=100000000 --config:lazyDelta=100000000 --import "$nd" \
    > "$WORK/p1_5/${short}_k3nonat.log" 2>&1
  k3_nonat_rc=$(awk -F= '/^RC=/{print $2}' "$WORK/p1_5/${short}_k3nonat.m")
  k3_nonat_ms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/p1_5/${short}_k3nonat.m")
  k3_nonat_msg=$(head -n 2 "$WORK/p1_5/${short}_k3nonat.log" | tr '\n' ' ' | cut -c1-120)
  [[ "$k3_nonat_rc" -eq 124 ]] && p15_timed_out=$((p15_timed_out + 1))

  echo -e "${thm}\t${k2_nonat_rc}\t${k2_nonat_msg}\t${k3_nat_rc}\t${k3_nat_ms}\t${k3_nonat_rc}\t${k3_nonat_ms}\t${k3_nonat_msg}" >> "$WORK/p1_5_nonat.tsv"
done
cat "$WORK/p1_5_nonat.tsv"
rec "r-p1-p1_5-timeouts${p15_timed_out}"
publish

echo "=== Phase F: Requirements profile & top-20 declarations per kernel ==="
cat "$WORK/profile_summary.txt"
cat "$WORK/profile_summary_user.txt"

LC_ALL=C sort -t$'\t' -k3,3nr "$WORK/k1_decl_times.tsv" | head -n 60 > "$WORK/k1_top60.tsv"
LC_ALL=C sort -t$'\t' -k3,3nr "$WORK/k3_decl_times.tsv" | head -n 60 > "$WORK/k3_top60.tsv"

# Build candidate pool for k2 per-declaration timing + isolated MaxRSS on k1/k3 top-20 declarations
{
  head -n 35 "$WORK/k1_top60.tsv" | awk -F'\t' '{print $1}'
  head -n 35 "$WORK/k3_top60.tsv" | awk -F'\t' '{print $1}'
  printf '%s\n' \
    X86Min.SeedA.load_eq \
    X86Min.SeedA.iter_false_none \
    X86Min.SeedA.eof_false_none \
    X86Min.SeedB.load_eq \
    X86Min.SeedB.iter_false_0 \
    X86Min.SeedB.eof_false_0 \
    SporosX1.stage1_oracle_exists_target \
    SporosX1.stage1_final_target \
    SporosX1.stage1_final_exit2_target \
    Sporos.Labels.labels_sound \
    Sporos.Labels.measured_sound
} | awk '!seen[$0]++ && $0 != "Quot" && NF > 0' > "$WORK/k2_candidates.txt"
echo "k2_candidate_count=$(wc -l < "$WORK/k2_candidates.txt")"

awk -F'\t' '{print $1}' "$WORK/k1_top60.tsv" | head -n 20 > "$WORK/k1_top20_names.txt"
awk -F'\t' '{print $1}' "$WORK/k3_top60.tsv" | head -n 20 > "$WORK/k3_top20_names.txt"

cat > "$WORK/export_one_cone.sh" <<'EOF'
#!/usr/bin/env bash
set -uo pipefail
WORK="$1"
idx="$2"
decl="$3"
thru="$WORK/cones/${idx}_thru.ndjson"
bef="$WORK/cones/${idx}_before.ndjson"
mod=$(awk -F'\t' -v d="$decl" '$1 == d { print $2; exit }' "$WORK/part/const_to_module.tsv")
if [[ -z "$mod" ]]; then
  mod=$(sed -n 's/^_private\.\(.*\)\.0\..*/\1/p' <<< "$decl")
fi
if [[ -z "$mod" ]]; then
  mod="Init"
fi
if ! lean4export "$mod" -- "$decl" < /dev/null > "$thru" 2>/dev/null || [[ ! -s "$thru" ]]; then
  b0_mods=$(tr '\n' ' ' < "$WORK/part/batch_0.mods")
  if lean4export $b0_mods -- "$decl" < /dev/null > "$thru" 2>/dev/null && [[ -s "$thru" ]]; then
    mod=$(head -n 1 "$WORK/part/batch_0.mods")
  else
    rm -f "$thru"
    for bf in "$WORK/part"/batch_*.mods; do
      [[ "$(basename "$bf")" == "batch_0.mods" ]] && continue
      bm=$(tr '\n' ' ' < "$bf")
      if lean4export $bm -- "$decl" < /dev/null > "$thru" 2>/dev/null && [[ -s "$thru" ]]; then
        mod="$bm"
        break
      fi
      rm -f "$thru"
    done
  fi
fi
if [[ ! -s "$thru" ]]; then
  rm -f "$thru" "$bef"
  exit 1
fi
if ! p1_profile_export --strip-decl "$thru" "$bef" < /dev/null 2>/dev/null || [[ ! -s "$bef" ]]; then
  rm -f "$thru" "$bef"
  exit 1
fi
echo "$mod" > "$WORK/cones/${idx}.mod"
exit 0
EOF
chmod 755 "$WORK/export_one_cone.sh"

echo -e "decl\tmod\tcone_lines\tk2_delta_ms\tk2_thru_ms\tk2_before_ms\tk2_thru_rss_kib\tk2_before_rss_kib" > "$WORK/k2_candidates_measured.tsv"
echo -e "decl\tmod\tk1_thru_ms\tk1_before_ms\tk1_thru_rss_kib\tk1_before_rss_kib\tk3_thru_ms\tk3_before_ms\tk3_thru_rss_kib\tk3_before_rss_kib" > "$WORK/k1_k3_isolated_rss.tsv"

mapfile -t cands < "$WORK/k2_candidates.txt"
n_cands=${#cands[@]}
for ((base=0; base<n_cands; base+=16)); do
  end=$((base + 16))
  (( end > n_cands )) && end="$n_cands"
  for ((i=base; i<end; i++)); do
    idx=$((i + 1))
    "$WORK/export_one_cone.sh" "$WORK" "$idx" "${cands[$i]}" < /dev/null &
  done
  wait
  for ((i=base; i<end; i++)); do
    idx=$((i + 1))
    decl="${cands[$i]}"
    thru="$WORK/cones/${idx}_thru.ndjson"
    bef="$WORK/cones/${idx}_before.ndjson"
    [[ -s "$thru" && -s "$bef" ]] || continue
    mod=$(cat "$WORK/cones/${idx}.mod")
    clines=$(wc -l < "$thru")
    "$WORK/bin/p1_rusage" "$WORK/cones/${idx}_k2t.m" nanoda_bin "$WORK/nanoda_t1.json" < "$thru" > /dev/null 2>&1 || true
    "$WORK/bin/p1_rusage" "$WORK/cones/${idx}_k2b.m" nanoda_bin "$WORK/nanoda_t1.json" < "$bef" > /dev/null 2>&1 || true
    k2_tms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/cones/${idx}_k2t.m")
    k2_trss=$(awk -F= '/^RSS_KIB=/{print $2}' "$WORK/cones/${idx}_k2t.m")
    k2_bms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/cones/${idx}_k2b.m")
    k2_brss=$(awk -F= '/^RSS_KIB=/{print $2}' "$WORK/cones/${idx}_k2b.m")
    k2_dms=$((k2_tms - k2_bms))
    echo -e "${decl}\t${mod}\t${clines}\t${k2_dms}\t${k2_tms}\t${k2_bms}\t${k2_trss}\t${k2_brss}" >> "$WORK/k2_candidates_measured.tsv"

    if grep -qxF "$decl" "$WORK/k1_top20_names.txt" || grep -qxF "$decl" "$WORK/k3_top20_names.txt"; then
      "$WORK/bin/p1_rusage" "$WORK/cones/${idx}_k1t.m" p1_k1_replay "$thru" < /dev/null > /dev/null 2>&1 || true
      "$WORK/bin/p1_rusage" "$WORK/cones/${idx}_k1b.m" p1_k1_replay "$bef" < /dev/null > /dev/null 2>&1 || true
      "$WORK/bin/p1_rusage" "$WORK/cones/${idx}_k3t.m" lean4lean $k3_fuel_flags --import "$thru" < /dev/null > /dev/null 2>&1 || true
      "$WORK/bin/p1_rusage" "$WORK/cones/${idx}_k3b.m" lean4lean $k3_fuel_flags --import "$bef" < /dev/null > /dev/null 2>&1 || true
      k1_tms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/cones/${idx}_k1t.m")
      k1_trss=$(awk -F= '/^RSS_KIB=/{print $2}' "$WORK/cones/${idx}_k1t.m")
      k1_bms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/cones/${idx}_k1b.m")
      k1_brss=$(awk -F= '/^RSS_KIB=/{print $2}' "$WORK/cones/${idx}_k1b.m")
      k3_tms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/cones/${idx}_k3t.m")
      k3_trss=$(awk -F= '/^RSS_KIB=/{print $2}' "$WORK/cones/${idx}_k3t.m")
      k3_bms=$(awk -F= '/^MILLIS=/{print $2}' "$WORK/cones/${idx}_k3b.m")
      k3_brss=$(awk -F= '/^RSS_KIB=/{print $2}' "$WORK/cones/${idx}_k3b.m")
      echo -e "${decl}\t${mod}\t${k1_tms}\t${k1_bms}\t${k1_trss}\t${k1_brss}\t${k3_tms}\t${k3_bms}\t${k3_trss}\t${k3_brss}" >> "$WORK/k1_k3_isolated_rss.tsv"
    fi
    rm -f "$WORK/cones/${idx}"_* "$WORK/cones/${idx}.mod"
  done
done

{ head -n 1 "$WORK/k2_candidates_measured.tsv"; tail -n +2 "$WORK/k2_candidates_measured.tsv" | LC_ALL=C sort -t$'\t' -k4,4nr | head -n 20; } > "$WORK/k2_top20.tsv"
head -n 20 "$WORK/k1_top60.tsv" > "$WORK/k1_top20.tsv"
head -n 20 "$WORK/k3_top60.tsv" > "$WORK/k3_top20.tsv"

echo "=== k1 top 20 ==="
cat "$WORK/k1_top20.tsv"
echo "=== k2 top 20 ==="
cat "$WORK/k2_top20.tsv"
echo "=== k3 top 20 ==="
cat "$WORK/k3_top20.tsv"

rec "r-p1-profile-done"
rec "r-worst-rc${worst_rc}"
publish
trap - EXIT TERM INT
rm -rf "$WORK"
echo "P1_JOB_COMPLETE worst_rc=$worst_rc"
exit "$worst_rc"
