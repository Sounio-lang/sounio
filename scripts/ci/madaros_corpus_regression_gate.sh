#!/usr/bin/env bash
# Run the run-pass corpus under the MODULAR MADAROS compiler and fail only on
# regressions against a checked-in baseline.
#
# Why this exists
# ---------------
# CI's `full-test-suite` runs souc-stage2 (lean_single), the frozen bootstrap
# seed. Most language guarantees live in the modular Madaros compiler, which
# lean_single does not implement. Measured on 2026-07-26: three silent
# miscompiles (#1454/#1194, #1474, #1475) were fully green in CI while Madaros
# computed wrong answers -- and one was corrupting a dissertation-path PBPK
# variance decomposition into the wrong pharmacological conclusion.
#
# The pre-existing Madaros lane (`madaros_changed_tests_gate.sh`) runs only
# tests that BOTH changed in the PR and carry `//@ requires: madaros`, and skips
# entirely when there are none. It could not have caught any of those defects,
# because they broke existing, unchanged tests.
#
# Why a baseline instead of "must be all green"
# ---------------------------------------------
# Madaros is less mature than lean_single on several paths, so the corpus has
# genuine pre-existing failures under it. A gate that is red on arrival is a
# gate everyone learns to ignore. This compares the failure LIST against a
# checked-in baseline and blocks only on entries that are NEW -- the same
# discipline this repository already applies by hand ("compare the list, not the
# totals", because pass/known-failure totals wobble run to run on an unchanged
# tree).
#
# Entries that disappear are reported but do not block: fixing a test must never
# be what turns CI red.
#
# Usage
#   SOUNIO_MADAROS_CORPUS_BIN=/path/to/madaros bash scripts/ci/madaros_corpus_regression_gate.sh
#   SOUNIO_MADAROS_CORPUS_REFRESH=1 ...   # compare, then refresh (main CI nightly only)

set -uo pipefail
export LC_ALL=C

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

BASELINE="tests/madaros_corpus_baseline.txt"
MADAROS="${SOUNIO_MADAROS_CORPUS_BIN:-}"
REFRESH="${SOUNIO_MADAROS_CORPUS_REFRESH:-0}"
JOBS="${SOUNIO_TEST_JOBS:-4}"

fail() {
  echo "[madaros-corpus] FAIL: $*" >&2
  exit 1
}

# The default invocation still compares (or refreshes) the entire corpus.
[[ ${SOUNIO_MADAROS_CORPUS_SHARD+x} == ${SOUNIO_MADAROS_CORPUS_SHARDS+x} ]] \
  || fail "invalid shard configuration: set both shard index and count"
SHARD="${SOUNIO_MADAROS_CORPUS_SHARD-0}"
SHARDS="${SOUNIO_MADAROS_CORPUS_SHARDS-1}"
[[ "$SHARD" =~ ^(0|[1-9][0-9]{0,2})$ && "$SHARDS" =~ ^[1-9][0-9]{0,2}$ ]] && (( SHARD < SHARDS )) \
  || fail "invalid shard $SHARD of $SHARDS"
[[ "$SHARDS" == 1 || "$REFRESH" != 1 ]] || fail "baseline refresh requires the full corpus"

if [[ "$REFRESH" == 1 ]]; then
  [[ "${GITHUB_ACTIONS:-}" == true && "${GITHUB_REF:-}" == refs/heads/main &&
     ( "${GITHUB_EVENT_NAME:-}" == schedule || "${GITHUB_EVENT_NAME:-}" == workflow_dispatch ) ]] \
    || fail "baseline refresh requires a scheduled or manually dispatched main CI job"
  [[ -n "${GITHUB_SHA:-}" && "$(git rev-parse HEAD)" == "$GITHUB_SHA" ]] \
    || fail "baseline refresh checkout does not match the CI source SHA"
fi

[[ -n "$MADAROS" ]] || fail "SOUNIO_MADAROS_CORPUS_BIN must name a current-source Madaros ELF"
[[ -x "$MADAROS" ]] || fail "not executable: $MADAROS"

# The raw Madaros ELF needs far more stack than the default 8 MiB. This gate
# execs it directly (bin/souc and bin/madaros raise the stack; this does not go
# through them), so it raises the limit here, in its own shell, before anything
# spawns: xargs and every run_one.sh inherit it.
#
# Measured 2026-09-15 on the workspace pod: under `ulimit -s 8192`, 47 of the 56
# programs on the #2507 regression list SIGSEGVed inside
# `run_check_mode: about to check N modules`; under 1048576 the same binaries
# gave ordinary diagnostics (e.g. dissertation_pbpk14_model_form_uc.sio ->
# error[E259]). Exit 139 is reported below as "the compiler CRASHED", and a
# refresh writes it into the baseline, so a small stack does not produce a
# weaker verdict -- it produces false crashes. If the limit cannot be raised,
# refuse to measure.
CORPUS_STACK_KB="${SOUNIO_MADAROS_CORPUS_STACK_KB:-1048576}"
[[ "$CORPUS_STACK_KB" =~ ^([1-9][0-9]*|unlimited)$ ]] \
  || fail "SOUNIO_MADAROS_CORPUS_STACK_KB must be a positive KiB count or 'unlimited', got '$CORPUS_STACK_KB'"
ulimit -s "$CORPUS_STACK_KB" 2>/dev/null \
  || fail "cannot raise the stack to $CORPUS_STACK_KB KiB (soft $(ulimit -s), hard $(ulimit -Hs)) -- compiles would SIGSEGV and read as compiler crashes; no verdict"
[[ "$(ulimit -s)" == "$CORPUS_STACK_KB" ]] \
  || fail "stack is $(ulimit -s) KiB after requesting $CORPUS_STACK_KB -- no verdict"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-madaros-corpus.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

echo "[madaros-corpus] compiler: $MADAROS"
"$MADAROS" --version 2>&1 | head -1 | sed 's/^/[madaros-corpus] /'
echo "[madaros-corpus] stack: ulimit -s $(ulimit -s) KiB (SOUNIO_MADAROS_CORPUS_STACK_KB)"

# Only run-pass programs. compile-fail and typecheck-fail tests have their own
# gates and their verdicts are engine-specific by design.
# Exclude files that are not programs. Library leaves and `//@ ignore` files
# compile fine and then die with SIGSEGV because the ELF has no entry point --
# 11 of them sat in the baseline as `run` failures, saying nothing about the
# compiler. Same blind spot the parity gate had (#1601, #1593).
#
# Only these two exclusions. `//@ check-only` is deliberately NOT one: measured
# on the parity side, 15 check-only files also declare //@ run-pass and have a
# main, and one check-only file with no run-pass executes and agrees across both
# engines. The marker says which harness checks the file, not whether it runs.
#
# Filtered HERE rather than inside run_one.sh so the count below is the number
# actually exercised. Reporting 1699 while skipping 11 of them is the kind of
# misleading instrument this gate exists to catch.
corpus_is_program() {
    local f="$1"
    head -n 8 "$f" | grep -qE '^//@[[:space:]]*ignore\b' && return 1
    grep -qE '^[[:space:]]*(pub[[:space:]]+)?fn[[:space:]]+main[[:space:]]*\(' "$f"
}
# Bash glob order is byte-stable with LC_ALL=C. Stripe the same checkout
# across runners before inspecting files, so each source is read on one shard.
shopt -s nullglob
ALL_SIO=(tests/run-pass/*.sio)
PROGRAMS=()
skipped=0
for ((i=SHARD; i<${#ALL_SIO[@]}; i+=SHARDS)); do
    f=${ALL_SIO[i]}
    if corpus_is_program "$f"; then PROGRAMS+=("$f"); else skipped=$((skipped + 1)); fi
done
[[ ${#PROGRAMS[@]} -gt 0 ]] || fail "no programs found under tests/run-pass"
echo "[madaros-corpus] shard: $SHARD of $SHARDS"
echo "[madaros-corpus] programs: ${#PROGRAMS[@]} (skipped $skipped: //@ ignore or no fn main)"

# Dynlink run-pass programs compile, then the dynamic loader exits 127 unless
# the probe libraries and libzstd are on LD_LIBRARY_PATH. The dedicated dynlink
# gate builds them; this gate has to as well, or those programs fail for a
# missing file rather than a compiler defect.
DYNLIB="$WORK/dynlib"
mkdir -p "$DYNLIB"
if [[ -f tests/fixtures/kl14b/kl14b_probe.c ]]; then
  gcc -shared -fPIC -O0 -o "$DYNLIB/libkl14b_probe.so" tests/fixtures/kl14b/kl14b_probe.c
  gcc -shared -fPIC -O0 -o "$DYNLIB/libkl14c_probe.so" tests/fixtures/kl14c/kl14c_probe.c
  gcc -shared -fPIC -O0 -o "$DYNLIB/libkl14d_a.so" tests/fixtures/kl14d/lib_a.c
  gcc -shared -fPIC -O0 -o "$DYNLIB/libkl14d_b.so" tests/fixtures/kl14d/lib_b.c
  [[ -f tests/fixtures/kl14d/lib_dl.c ]] && gcc -shared -fPIC -O0 -o "$DYNLIB/libkl14d_dl.so" tests/fixtures/kl14d/lib_dl.c
  [[ -f tests/fixtures/kl14d/lib_align.c ]] && gcc -shared -fPIC -O0 -o "$DYNLIB/libkl14d_align.so" tests/fixtures/kl14d/lib_align.c
  if ! ldconfig -p 2>/dev/null | grep -q 'libzstd.so.1 '; then
    ZSTD_SO="$(find /usr/lib /lib /usr/lib64 -name 'libzstd.so.1*' 2>/dev/null | head -1 || true)"
    if [[ -n "$ZSTD_SO" ]]; then
      cp -Lf "$ZSTD_SO" "$DYNLIB/libzstd.so.1"
    fi
  fi
  export LD_LIBRARY_PATH="$DYNLIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "[madaros-corpus] dynlink libs: $DYNLIB"
fi

cat > "$WORK/run_one.sh" <<'INNER'
#!/usr/bin/env bash
src="$1"
name="$(basename "$src")"
# Heartbeat: written before the early exits below, so every selected program
# answers exactly once regardless of verdict. The gate asserts on this file
# because actual.txt only records failures -- an empty actual.txt must mean
# "all passed", never "the instrument answered nothing".
printf '%s\n' "$name" >> "$WORK/ran.txt"
elf="$WORK/${name%.sio}.elf"

# Some historical engine controls must keep their run-pass path. A
# negative contract is mandatory, never a skip or a baseline candidate.
# Only digest-pinned controls can opt in. A crash, another diagnostic,
# successful compilation or an emitted artifact must fail even on refresh.
if grep -qxE '^//@[[:blank:]]*compile-fail[[:space:]]*' "$src"; then
  log="$elf.refusal"
  "$MADAROS" compile "$src" -o "$elf" >"$log" 2>&1
  rc=$?
  if [[ $rc == 1 && ! -e "$elf" ]] && python3 - "$src" "$log" <<'CHECK_REFUSAL'
import hashlib
import json
import re
import sys
from pathlib import Path

source, log = map(Path, sys.argv[1:])
pins = json.loads(Path("tests/engine_parity_controls.json").read_text())
if pins.get(source.stem) != hashlib.sha256(source.read_bytes()).hexdigest():
    sys.exit("missing or stale engine control digest")
expected = re.findall(r"^//@ error-pattern-madaros: (.+)$", source.read_text(), re.M)
actual = re.findall(r"^error(\[E[0-9]+\])", log.read_text(), re.M)
if len(expected) != 1 or actual != expected:
    sys.exit(f"expected {expected}, got {actual}")
CHECK_REFUSAL
  then
    exit 0
  fi
  echo "[madaros-corpus] invalid refusal for $name (exit $rc)" >&2
  tail -n 12 "$log" >&2
  exit 1
fi

# A test declaring an environment feature we are not providing is not a failure.
if grep -qE '^//@ requires: (gpu|llvm|lean_single)' "$src" 2>/dev/null ||
   grep -qE '^//@ known-failure' "$src" 2>/dev/null; then
  # Skipping a fixture cannot establish that its prior failure is fixed.
  printf '%s\n' "$name" >> "$WORK/skipped.txt"
  exit 0
fi

# The status is captured BEFORE any test, because inside `if ! cmd; then` the
# value of $? is the negation's status and always 0 -- which would classify
# every kill as an ordinary compile failure, the exact reading this guards.
"$MADAROS" compile "$src" -o "$elf" >/dev/null 2>&1
_rc=$?
if [ "$_rc" -ne 0 ]; then
  # Three different things exit non-zero here, and they are not interchangeable.
  #
  #   137 = 128+SIGKILL(9)   the kernel killed the compiler from outside. Under
  #                          SOUNIO_TEST_JOBS=nproc on this pod the OOM killer
  #                          takes compiler processes. Nothing is wrong with the
  #                          program; the measurement did not happen.
  #   139 = 128+SIGSEGV(11)  the compiler CRASHED on this program. That is the
  #                          most serious finding this gate can make, and it is
  #                          about the compiler, not the environment.
  #   other                  the compiler rejected the program.
  #
  # An earlier version of this guard collapsed 137 and 139 into "killed by the
  # kernel" and voided the whole run for either. A new regression that made
  # Madaros segfault would have been reported as "no verdict -- raise your JOBS
  # setting". Suppressing a compiler crash to avoid a false regression trades
  # one wrong answer for a worse one.
  if [ "$_rc" -eq 137 ]; then
    printf '%s %s\n' "$name" "$_rc" >> "$WORK/killed.txt"
    exit 0
  fi
  if [ "$_rc" -eq 139 ]; then
    printf '%s\n' "$name" >> "$WORK/crashed.txt"
    echo "$name compile"
    exit 0
  fi
  echo "$name compile"
  exit 0
fi
chmod +x "$elf" 2>/dev/null
# A test may state its own run bound (`//@ timeout: SECONDS`, as the stdlib and
# run-pass harnesses honour); the default stays 30 s.
tmo="$(sed -n 's|^//@[[:space:]]*timeout:[[:space:]]*\([0-9][0-9]*\)[[:space:]]*$|\1|p' "$src" | head -1)"
stdout_file="$elf.stdout"
trap 'rm -f "$stdout_file"' EXIT
"$WORK/timeout_run.sh" "$elf" "${tmo:-30}" > "$stdout_file" || { echo "$name run"; exit 0; }

# If the test declares an expected marker, assert it. Exit status alone is not
# evidence: a CPC 2026 receipt was found compiling, exiting 0 and printing ZERO
# BYTES under Madaros while lean_single printed the full receipt, and this gate
# reported it as newly fixed (#1498). A program that produces nothing scored the
# same as one that produced the right answer.
# Both directives require literal substrings, not whole lines or ordered
# matches. Strip only the separator space; indentation can be significant.
missing="$(OUTPUT="$stdout_file" awk '
  sub(/^\/\/@[[:blank:]]*expect-stdout(-contains)?:[[:blank:]]?/, "") {
    sub(/\r$/, "")
    required[++n] = $0
    pending++
  }
  END {
    while (pending && (rc = getline line < ENVIRON["OUTPUT"]) > 0) {
      for (i in required) {
        if (length(required[i]) && index(line, required[i])) {
          delete required[i]
          pending--
        }
      }
    }
    if (rc < 0) exit 2
    for (i = 1; i <= n; i++)
      if (i in required) print "missing stdout: " required[i]
  }
' "$src")" || exit 1
if [[ -n "$missing" ]]; then
  printf '%s\n' "$missing" > "$elf.missing" || exit 1
  echo "$name stdout"
fi
exit 0
INNER
chmod +x "$WORK/run_one.sh"

cat > "$WORK/timeout_run.sh" <<'TR'
#!/usr/bin/env bash
timeout "${2:-30}" "$1" 2>/dev/null
TR
chmod +x "$WORK/timeout_run.sh"
export MADAROS WORK

: > "$WORK/ran.txt"
: > "$WORK/killed.txt"
: > "$WORK/crashed.txt"
: > "$WORK/skipped.txt"
printf '%s\n' "${PROGRAMS[@]}" \
  | xargs -P "$JOBS" -I{} "$WORK/run_one.sh" {} \
  | sort > "$WORK/actual.txt" || fail "corpus worker pipeline failed -- no verdict"

# Completeness floor: every selected program must have heartbeated. A dead
# xargs or a broken run_one leaves actual.txt empty, which the comparison
# below would read as "no new failures" -- zero evidence reading green.
sort -u -o "$WORK/ran.txt" "$WORK/ran.txt"
RAN_COUNT="$(grep -c . "$WORK/ran.txt" || true)"
if [[ "$RAN_COUNT" -ne "${#PROGRAMS[@]}" ]]; then
  printf '%s\n' "${PROGRAMS[@]##*/}" | sort > "$WORK/expected.txt"
  comm -13 "$WORK/ran.txt" "$WORK/expected.txt" > "$WORK/unanswered.txt"
  fail "incomplete run: $RAN_COUNT of ${#PROGRAMS[@]} programs answered; $(wc -l < "$WORK/unanswered.txt" | tr -d ' ') silent (first 10): $(head -10 "$WORK/unanswered.txt" | tr '\n' ' ')"
fi

ACTUAL_COUNT="$(wc -l < "$WORK/actual.txt" | tr -d ' ')"
echo "[madaros-corpus] failures observed: $ACTUAL_COUNT / ${#PROGRAMS[@]}"

# Ordered BEFORE the refresh path deliberately. `SOUNIO_MADAROS_CORPUS_REFRESH=1`
# rewrites the baseline and exits, so with this check after it a run whose
# compilers were killed could persist its own damage as the new authority --
# the corrupted measurement becoming the thing every later run is compared
# against. A refresh is the one operation that must not proceed on an
# incomplete run.
# A run in which the kernel killed compiler processes cannot be compared to a
# baseline at all: the programs it killed are indistinguishable, in actual.txt,
# from programs this change broke. Refuse the comparison rather than report it.
KILLED_COUNT="$(grep -c . "$WORK/killed.txt" 2>/dev/null || true)"
if [ "${KILLED_COUNT:-0}" -gt 0 ]; then
  echo "[madaros-corpus] $KILLED_COUNT compiler process(es) were KILLED by the kernel:" >&2
  sed 's/^/    ! /' "$WORK/killed.txt" >&2
  echo "" >&2
  echo "This run cannot be compared against the baseline. A killed compile is" >&2
  echo "indistinguishable from a broken program once it reaches actual.txt, so" >&2
  echo "the regression list would name programs nothing is wrong with." >&2
  echo "" >&2
  echo "JOBS was $JOBS. On this pod, SOUNIO_TEST_JOBS=6 completes; nproc does not." >&2
  fail "the instrument was killed mid-run -- no verdict, not a regression"
fi

# Crashes are reported by name and still flow into the ordinary comparison, so
# a NEW one fails the gate as a regression -- which is what it is. They are
# surfaced here as well because "<name> compile" in a regression list reads as
# "the compiler rejected this program", and a segfault is a different and worse
# statement about the compiler.
CRASHED_COUNT="$(grep -c . "$WORK/crashed.txt" 2>/dev/null || true)"
if [ "${CRASHED_COUNT:-0}" -gt 0 ]; then
  echo "[madaros-corpus] $CRASHED_COUNT program(s) SEGFAULTED the compiler (exit 139):" >&2
  sed 's/^/    !! /' "$WORK/crashed.txt" >&2
  echo "    these are counted as compile failures below, not excused" >&2
fi


[[ -f "$BASELINE" ]] || fail "missing baseline $BASELINE"

awk '!/^[[:space:]]*(#|$)/' "$BASELINE" | sort -u > "$WORK/baseline.txt" \
  || fail "cannot read existing baseline"

# Preserve baseline entries whose fixtures were skipped. The refresh is a
# measurement of the selected, runnable corpus, not a reclassification.
awk 'FILENAME == ARGV[1] { skipped[$0] = 1; next } $1 in skipped' \
  "$WORK/skipped.txt" "$WORK/baseline.txt" > "$WORK/unmeasured.txt" \
  || fail "cannot identify unmeasured baseline entries"
sort -u "$WORK/actual.txt" "$WORK/unmeasured.txt" > "$WORK/observed.txt" \
  || fail "cannot combine measured failures and unmeasured entries"
mv "$WORK/observed.txt" "$WORK/actual.txt" || fail "cannot install comparison results"
RETAINED_COUNT="$(wc -l < "$WORK/unmeasured.txt" | tr -d ' ')"

if (( SHARDS > 1 )); then
  # Only this shard can report a previously failing program as fixed.
  awk 'NR == FNR { selected[$0] = 1; next } $1 in selected' \
    "$WORK/ran.txt" "$WORK/baseline.txt" > "$WORK/shard-baseline.txt" || fail "cannot select shard baseline"
  mv "$WORK/shard-baseline.txt" "$WORK/baseline.txt" || fail "cannot install shard baseline"
fi

comm -13 "$WORK/baseline.txt" "$WORK/actual.txt" > "$WORK/new.txt" || fail "cannot compare baseline"
comm -23 "$WORK/baseline.txt" "$WORK/actual.txt" > "$WORK/fixed.txt" || fail "cannot compare baseline"

FIXED_COUNT="$(wc -l < "$WORK/fixed.txt" | tr -d ' ')"
if [[ "$FIXED_COUNT" -gt 0 ]]; then
  echo "[madaros-corpus] $FIXED_COUNT baseline entries now PASS -- refresh the baseline to lock them in:"
  sed 's/^/    + /' "$WORK/fixed.txt"
fi

NEW_COUNT="$(wc -l < "$WORK/new.txt" | tr -d ' ')"
if [[ "$NEW_COUNT" -gt 0 ]]; then
  echo "[madaros-corpus] $NEW_COUNT NEW failure(s) under Madaros:" >&2
  sed 's/^/    - /' "$WORK/new.txt" >&2
  # Show WHY, for the first few. The list above names the program and the stage
  # and nothing else; the compiler's own message was sent to /dev/null by
  # run_one.sh. Without it a new failure cannot be told apart from a stale
  # baseline without rebuilding the compiler by hand. Re-running costs one
  # compile per new failure and happens only on a red run.
  _shown=0
  while read -r _name _stage; do
    [[ "$_shown" -ge 10 ]] && { echo "    (diagnostics shown for the first 10 only)" >&2; break; }
    _src=""
    for _p in "${PROGRAMS[@]}"; do
      if [[ "$(basename "$_p")" == "$_name" ]]; then _src="$_p"; break; fi
    done
    [[ -n "$_src" ]] || continue
    _elf="$WORK/${_name%.sio}.elf"
    echo "" >&2
    echo "    ---- $_name ($_stage) ----" >&2
    if [[ "$_stage" == "compile" ]]; then
      "$MADAROS" compile "$_src" -o "$_elf" 2>&1 | tail -n 15 | cut -c1-300 | sed 's/^/    | /' >&2
      echo "    | compiler exit status: ${PIPESTATUS[0]}" >&2
    else
      _tmo="$(sed -n 's|^//@[[:space:]]*timeout:[[:space:]]*\([0-9][0-9]*\)[[:space:]]*$|\1|p' "$_src" | head -1)"
      timeout "${_tmo:-30}" "$_elf" 2>&1 | tail -n 15 | cut -c1-300 | sed 's/^/    | /' >&2
      echo "    | program exit status: ${PIPESTATUS[0]}" >&2
      if [[ "$_stage" == stdout ]]; then
        sed 's/^/    | /' "$_elf.missing" >&2
      fi
    fi
    _shown=$((_shown + 1))
  done < "$WORK/new.txt"
  echo "" >&2
  echo "These pass on the baseline and fail on this change. CI's full-test-suite" >&2
  echo "runs lean_single and will not show this." >&2
  fail "regression under the modular Madaros compiler"
fi

echo "[madaros-corpus] PASS: no new failures under Madaros ($ACTUAL_COUNT measured failures, $RETAINED_COUNT unmeasured retained, $FIXED_COUNT newly fixed)"

if [[ "$REFRESH" == 1 ]]; then
  # This is reached only after the complete measurement and regression check.
  # Write the measured candidate atomically; CI uploads it for review.
  candidate="$(mktemp "$BASELINE.XXXXXX")" || fail "cannot allocate baseline candidate"
  {
    echo "# Failure baseline for tests/run-pass under the modular Madaros compiler."
    echo "# Generated by the main CI nightly corpus job (ADR-028 D-12)."
    echo "# Source: $GITHUB_SHA"
    echo "# This file was generated under ulimit -s $(ulimit -s) KiB."
    echo "# One entry per failing program: compile, run, or stdout."
    echo "# Unmeasured known failures are retained. New failures block a refresh."
    cat "$WORK/actual.txt"
  } > "$candidate" || { rm -f "$candidate"; fail "cannot write baseline candidate"; }
  chmod --reference="$BASELINE" "$candidate" || { rm -f "$candidate"; fail "cannot preserve baseline permissions"; }
  mv "$candidate" "$BASELINE" || { rm -f "$candidate"; fail "cannot install baseline candidate"; }
  echo "[madaros-corpus] baseline refreshed: $BASELINE"
fi
