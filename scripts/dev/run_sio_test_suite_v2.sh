#!/usr/bin/env bash
# Self-hosted Sounio test suite runner - Version 2 with parallel execution and JUnit output
#
# New features:
#   - Parallel test execution (background jobs with job limit)
#   - JUnit/XML output format for CI integration
#   - New annotations: @known-failure, @skip-if, @requires, @flaky
#
# Annotations:
#   //@ run-pass              — expect exit 0
#   //@ compile-fail          — expect a compiler diagnostic, not a timeout or signal
#   //@ ignore                — skip this test
#   //@ check-only            — compile only, do not execute
#   //@ expect-stdout: X      — stdout must contain X (run-pass only)
#   //@ expect-stdout-contains: X — stdout must contain X (run-pass only)
#   //@ error-pattern: X      — rejection must contain X (compile-fail/typecheck-fail)
#   //@ error-pattern-madaros: X and //@ error-pattern-lean_single: Y
#                             — engine-specific diagnostics, in addition to shared patterns
#   //@ known-failure: REASON — documented accepted failure
#   //@ known-failure-lean_single: REASON — applies only on this compiler family
#   //@ known-failure-madaros: REASON — applies only on this compiler family
#   //@ xfail-expect: TEXT    — the known failure's output must contain TEXT
#                               (repeatable; enforced in every mode)
#   //@ xfail-exit: N         — the known failure's souc exit code must be N
#                               (124 = timeout); mismatch is a fresh FAIL
#   //@ skip-if: CONDITION    — conditional skip (e.g., skip-if: no-gpu)
#   //@ check-target: TRIPLE — select the target for a Madaros typecheck witness
#   //@ requires: FEATURE     — feature dependency (gpu|llvm|madaros|lean_single|slow|vendor-material)
#   //@ flaky                 — known flaky test
#   //@ timeout: SECONDS      — override default timeout
#   FILE.sio.madaros-stack-kib — Madaros worker stack in KiB (512 MiB to 1 GiB)
#                               unless MADAROS_STACK_KB was set by the caller
#
# Unknown `expect-*` / `expected-*` header keys fail the test. They used to
# be skipped silently, so `expect-stdout-contains` asserted nothing.
#
# The header is the leading run of `//@ ` lines, `//` comment lines and blank
# lines; the first other line ends it and nothing after it is read. A bare `//`
# (no trailing space) is a comment line too. It used to end the header, so a
# `//@ requires:` or `//@ expect-stdout:` placed after a `//` paragraph break
# was silently ignored (madaros_uninit_struct_local.sio, global_array_len1_index.sio,
# madaros_wide_struct_variance_field.sio, measured 2026-10-06).
# scripts/ci/test_annotation_coverage_gate.sh refuses a `//@ ` line past the
# header, so an annotation cannot go unread again.
#
# Usage:
#   bash scripts/dev/run_sio_test_suite_v2.sh [--filter PATTERN] [--verbose] [--format junit] [--jobs N]
#   bash scripts/dev/run_sio_test_suite_v2.sh --filter-prefix PREFIX [--verbose] [--format junit] [--jobs N]
#   bash scripts/dev/run_sio_test_suite_v2.sh --filter-exact BASENAME [--verbose] [--format junit] [--jobs N]
#   bash scripts/dev/run_sio_test_suite_v2.sh [--filter PATTERN] --list-tests
#   bash scripts/dev/run_sio_test_suite_v2.sh --test-list FILE [--verbose] [--format junit] [--jobs N]
#
# Environment:
#   SOUNIO_TEST_TARGET=<triple>  cross-compile target forwarded to the compiler,
#     e.g. aarch64-macos for running the suite on a Mac with a multi-target
#     Madaros (the raw positional interface ignores --target; the wrapper
#     switches to the `build` verb and ad-hoc signs Mach-O outputs on Darwin).
#     Unset keeps the historical default-target behavior.
#   SOUNIO_TEST_SOUC_BIN=<path>  override the compiler binary (a raw ELF is
#     routed through scripts/ci/souc-native-wrapper.sh).
#   SOUNIO_MADAROS_AVAILABLE=1  assert Madaros (unset for automatic selection).
#   SOUNIO_STDLIB_PATH=<dir>     forwarded to the compiler.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$SCRIPT_DIR/../lib/resolve_souc.sh" && -d "$SCRIPT_DIR/../../tests" ]]; then
    ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
else
    ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
cd "$ROOT_DIR"

# Cross-compile target knob (lie01d harness acceptance). SOUNIO_TEST_TARGET
# (e.g. aarch64-macos) is forwarded to the compiler wrapper, which switches
# to the `build` verb (the raw positional interface ignores --target) and
# ad-hoc signs Mach-O outputs on Darwin. Fail fast on a malformed value: a
# typo here would silently build for the wrong architecture.
if [[ -n "${SOUNIO_TEST_TARGET:-}" ]]; then
  case "$SOUNIO_TEST_TARGET" in
    *-*) export SOUNIO_TEST_TARGET ;;
    *) echo "error: SOUNIO_TEST_TARGET must be a target triple (e.g. aarch64-macos), got '$SOUNIO_TEST_TARGET'" >&2; exit 2 ;;
  esac
fi

# Harness-local override. SOUNIO_TEST_SOUC_BIN may point at one of two
# distinct interfaces:
#
#   1. A wrapper-style executable that accepts the harness subcommand
#      interface (check/run/compile/info), e.g. the rebuilt ontology
#      validation wrapper produced by scripts/ci/build_ontology_validation_souc.sh.
#      These are bash scripts (#!/usr/bin/env bash). Use them directly as
#      $SOUC_BIN so the harness calls them as `$SOUC_BIN check file.sio`.
#
#   2. A raw self-hosted ELF binary, e.g. the CI `souc-stage2` artifact,
#      which only accepts the raw `<src> <out>` interface and would treat
#      `check` as a source path. For these, route through the repo wrapper
#      at scripts/ci/souc-native-wrapper.sh, which translates subcommands to
#      the raw interface
#      via SOUNIO_SOUC_BIN.
#
# We discriminate by sniffing the first two bytes for a shebang.
if [[ -n "${SOUNIO_TEST_SOUC_BIN:-}" ]]; then
    if [[ -r "$SOUNIO_TEST_SOUC_BIN" ]] \
       && [[ "$(head -c 2 "$SOUNIO_TEST_SOUC_BIN" 2>/dev/null)" == "#!" ]]; then
        if [[ "$SOUNIO_TEST_SOUC_BIN" -ef "$ROOT_DIR/bin/souc" ]]; then
            # The harness override wins. A raw override would receive verbs untranslated.
            unset SOUNIO_SOUC_BIN
        else
            export SOUNIO_SOUC_BIN="$SOUNIO_TEST_SOUC_BIN"
        fi
        SOUC_BIN="$SOUNIO_TEST_SOUC_BIN"
    else
        export SOUNIO_SOUC_BIN="$SOUNIO_TEST_SOUC_BIN"
        SOUC_BIN="$ROOT_DIR/scripts/ci/souc-native-wrapper.sh"
    fi
fi
if [[ -n "${SOUNIO_TEST_NATIVE_BIN:-}" ]]; then
    export SOUC_NATIVE_BIN="$SOUNIO_TEST_NATIVE_BIN"
fi

source "$ROOT_DIR/scripts/lib/resolve_souc.sh"
sounio_require_souc

# ── Which compiler is under test (G8) ───────────────────────────────────────
# A local `make build` leaves gen3.elf in the tree. It does NOT replace
# bin/souc-lean-single-x86_64, which is what bin/souc execs for the lean_single
# engine, so a lean_single run measures the compiler as it was BEFORE the change
# and reports nothing about it -- silently, and with a green suite.
#
# This is not hypothetical. A reaction-literal feature was measured this way,
# pronounced inert because three compile-fail fixtures compiled cleanly, and was
# correct the whole time; run against gen3.elf directly the same fixtures gave
# E188/E189/E190.
#
# Madaros does not have this hole: bin/souc already resolves a local
# artifacts/self-hosted/madaros ahead of the committed ELF and says so. The
# lean_single path prints no provenance at all, which is why this lives here.
_sounio_engine_md5() {
    if [[ -r "$1" ]]; then md5sum "$1" 2>/dev/null | cut -c1-8; else echo "absent"; fi
}
# Resolve the engine the way the dispatcher actually will, not by inference
# from one path. With no override, $SOUC_BIN is bin/souc, whose default engine
# is Madaros whenever a Madaros ELF resolves -- the committed prebuilt
# bin/madaros-linux-x86_64 included (bin/souc auto-materializes it from the
# tracked .gz). Missing Madaros is not an implicit switch to the seed.
# The previous heuristic reported lean_single whenever artifacts/self-hosted/
# madaros was absent, so a run the committed Madaros prebuilt produced was
# bannered "engine=lean_single elf=bin/souc-lean-single-x86_64", md5 of a
# compiler that ran nothing. Measured 2026-10-29 on main 439b42c5: prebuilt
# materialized, no env set, no artifacts build -- the banner named lean_single
# (md5 2640b5b1) while every test executed on Madaros v0.80.0.
if [[ -n "${SOUNIO_TEST_SOUC_BIN:-}" && ! "$SOUC_BIN" -ef "$ROOT_DIR/bin/souc" ]]; then
    SOUNIO_ENGINE_KIND="explicit"
    SOUNIO_ENGINE_ELF="$SOUNIO_TEST_SOUC_BIN"
elif [[ ! "$SOUC_BIN" -ef "$ROOT_DIR/bin/souc" ]]; then
    SOUNIO_ENGINE_KIND="explicit"
    SOUNIO_ENGINE_ELF="$SOUC_BIN"
elif [[ -n "${SOUNIO_SOUC_BIN:-}" && -x "${SOUNIO_SOUC_BIN}" \
       && "$(head -c 2 "${SOUNIO_SOUC_BIN}" 2>/dev/null)" != '#!' ]]; then
    # bin/souc execs an explicit ELF override directly (raw lean_single CLI).
    SOUNIO_ENGINE_KIND="explicit"
    SOUNIO_ENGINE_ELF="$SOUNIO_SOUC_BIN"
elif [[ "${SOUNIO_SOUC_ENGINE:-}" == "lean_single" \
        || "${SOUNIO_SOUC_ENGINE:-}" == "lean-single" \
        || "${SOUNIO_SOUC_ENGINE:-}" == "leansingle" ]]; then
    # bin/souc's forced-legacy case accepts all three spellings
    # (lean_single|lean-single|leansingle). Matching only the first here
    # banners Madaros for a run that executes lean_single -- and bypasses the
    # lean_single staleness refusal below.
    SOUNIO_ENGINE_KIND="lean_single"
    SOUNIO_ENGINE_ELF="$ROOT_DIR/bin/souc-lean-single-x86_64"
    [[ -x "$SOUNIO_ENGINE_ELF" ]] || SOUNIO_ENGINE_ELF="$ROOT_DIR/bin/souc-linux-x86_64"
else
    # Mirror bin/souc's Madaros resolution order: MADAROS_RAW_BIN,
    # SOUNIO_MADAROS_BIN, host raw, the local artifacts build, then the
    # committed prebuilt. And, like bin/souc, attempt materialization of the
    # committed prebuilt BEFORE selecting, not only when nothing else
    # resolves: a checkout can refresh the tracked .gz/.sha256 while leaving
    # an older materialized ELF beside them, and bin/souc replaces that ELF
    # before dispatch. Selecting it here without materializing would hash the
    # compiler that is about to be replaced, not the one that runs. (The
    # materializer is a no-op when this tree has no compressed prebuilt.)
    _engine_banner_madaros=""
    source "$ROOT_DIR/scripts/lib/resolve_madaros.sh"
    if [[ -f "$ROOT_DIR/scripts/lib/materialize_madaros_prebuilt.sh" ]]; then
        # This script sets -uo pipefail, not -e: propagate a materialization
        # failure explicitly. bin/souc tolerates it only when a higher-
        # priority override resolves (that run never uses the prebuilt ELF);
        # with none, bin/souc stops before dispatch -- it means to exit with
        # the materializer's rc, though today the negated test in
        # `if ! bash ...; then _mat_rc=$?` turns that into exit 0 (measured
        # 2026-10-30). Exiting here matches that intent; continuing would
        # select the missing path and banner engine=madaros md5=absent for a
        # run that cannot start.
        _engine_banner_mat_rc=0
        bash "$ROOT_DIR/scripts/lib/materialize_madaros_prebuilt.sh" || _engine_banner_mat_rc=$?
        if [[ "$_engine_banner_mat_rc" -ne 0 ]]; then
            _engine_banner_override=""
            for _engine_banner_cand in "${MADAROS_RAW_BIN:-}" "${SOUNIO_MADAROS_BIN:-}" \
                    "$(sounio_madaros_host_raw || true)" \
                    "$ROOT_DIR/artifacts/self-hosted/madaros"; do
                if [[ -n "$_engine_banner_cand" && -x "$_engine_banner_cand" \
                      && "$(head -c 2 "$_engine_banner_cand" 2>/dev/null)" != '#!' ]]; then
                    _engine_banner_override="$_engine_banner_cand"
                    break
                fi
            done
            if [[ -z "$_engine_banner_override" ]]; then
                echo "harness: committed Madaros prebuilt failed to materialize (rc=$_engine_banner_mat_rc)" >&2
                echo "         and no higher-priority Madaros override resolves; bin/souc would exit the same way." >&2
                exit "$_engine_banner_mat_rc"
            fi
        fi
    fi
    for _engine_banner_cand in "${MADAROS_RAW_BIN:-}" "${SOUNIO_MADAROS_BIN:-}" \
            "$(sounio_madaros_host_raw || true)" \
            "$ROOT_DIR/artifacts/self-hosted/madaros" \
            "$ROOT_DIR/bin/madaros-linux-x86_64"; do
        if [[ -n "$_engine_banner_cand" && -x "$_engine_banner_cand" \
              && "$(head -c 2 "$_engine_banner_cand" 2>/dev/null)" != '#!' ]]; then
            _engine_banner_madaros="$_engine_banner_cand"
            break
        fi
    done
    SOUNIO_ENGINE_KIND="madaros"
    SOUNIO_ENGINE_ELF="${_engine_banner_madaros:-$ROOT_DIR/bin/madaros-linux-x86_64}"
    unset _engine_banner_madaros _engine_banner_cand _engine_banner_mat_rc _engine_banner_override
fi

# Refuse to guess: a newer local build of the engine that is NOT the one about
# to run means the result would describe the wrong compiler.
if [[ "$SOUNIO_ENGINE_KIND" == "lean_single" \
      && -f "$ROOT_DIR/gen3.elf" \
      && "$ROOT_DIR/gen3.elf" -nt "$SOUNIO_ENGINE_ELF" \
      && "${SOUNIO_TEST_ALLOW_STALE_ENGINE:-0}" != "1" ]]; then
    echo "harness: refusing to run -- a locally built gen3.elf is newer than the" >&2
    echo "         lean_single binary this run would use, so the result would" >&2
    echo "         describe the committed seed, not the tree." >&2
    echo "           would run:  $SOUNIO_ENGINE_ELF  (md5 $(_sounio_engine_md5 "$SOUNIO_ENGINE_ELF"))" >&2
    echo "           local build: $ROOT_DIR/gen3.elf  (md5 $(_sounio_engine_md5 "$ROOT_DIR/gen3.elf"))" >&2
    echo "         pick one:" >&2
    echo "           SOUNIO_TEST_SOUC_BIN=$ROOT_DIR/gen3.elf  $0 ...   # test the build" >&2
    echo "           SOUNIO_TEST_ALLOW_STALE_ENGINE=1         $0 ...   # test the seed, on purpose" >&2
    exit 2
fi

# Every run says what produced it, so no result can be quoted without it.
# stderr, not stdout: run_ontology_validation.sh captures this script's
# stdout under --list-tests as a literal test-path list (build_validated_harness_list
# reads every line as a fixture). A confirmation line on stdout was treated as
# a selected test and rejected as "non-kernel fixture" -- measured on CI,
# 2026-09-03, PR #2394. stdout here must be ONLY the test list or the JSON a
# caller asked for; every human-facing status line belongs on stderr, as the
# refusal branch above it already does.
echo "harness: engine=$SOUNIO_ENGINE_KIND elf=$SOUNIO_ENGINE_ELF md5=$(_sounio_engine_md5 "$SOUNIO_ENGINE_ELF")" >&2

# If SOUC_BIN resolved to a raw ELF (not a shell script), route through the
# subcommand wrapper so the harness can call `check`/`run`/`compile` correctly.
if [[ "$(head -c 2 "$SOUC_BIN" 2>/dev/null)" != "#!" ]]; then
    _NATIVE_WRAPPER="$ROOT_DIR/scripts/ci/souc-native-wrapper.sh"
    if [[ -f "$_NATIVE_WRAPPER" ]]; then
        export SOUNIO_SOUC_BIN="$SOUC_BIN"
        SOUC_BIN="$_NATIVE_WRAPPER"
        chmod +x "$_NATIVE_WRAPPER"
    fi
    unset _NATIVE_WRAPPER
fi

export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"

# Parse arguments
FILTER=""
FILTER_MODE="contains"
VERBOSE=""
FORMAT="text"
JOBS="${SOUNIO_TEST_JOBS:-$(nproc 2>/dev/null || echo 4)}"
JOBS_CLI_SET=0
LIST_TESTS=0
TEST_LIST_FILE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --filter)
            FILTER="$2"
            FILTER_MODE="contains"
            shift 2
            ;;
        --filter-prefix)
            FILTER="$2"
            FILTER_MODE="prefix"
            shift 2
            ;;
        --filter-exact)
            FILTER="$2"
            FILTER_MODE="exact"
            shift 2
            ;;
        --verbose)
            VERBOSE="1"
            shift
            ;;
        --format)
            FORMAT="$2"
            shift 2
            ;;
        --jobs)
            JOBS="$2"
            JOBS_CLI_SET=1
            shift 2
            ;;
        --list-tests)
            LIST_TESTS=1
            shift
            ;;
        --test-list)
            TEST_LIST_FILE="$2"
            shift 2
            ;;
        *)
            FILTER="$1"
            FILTER_MODE="contains"
            shift
            ;;
    esac
done

available_cpus() {
    if [[ -n "${SOUNIO_TEST_CPU_COUNT:-}" ]]; then
        printf '%s\n' "$SOUNIO_TEST_CPU_COUNT"
    else
        nproc 2>/dev/null || echo 4
    fi
}

available_memory_bytes() {
    if [[ -n "${SOUNIO_TEST_MEMORY_BYTES:-}" ]]; then
        printf '%s\n' "$SOUNIO_TEST_MEMORY_BYTES"
    elif [[ -r /sys/fs/cgroup/memory.max ]]; then
        local limit current
        read -r limit < /sys/fs/cgroup/memory.max
        if [[ "$limit" =~ ^[0-9]+$ ]]; then
            current=0
            if [[ -r /sys/fs/cgroup/memory.current ]]; then
                read -r current < /sys/fs/cgroup/memory.current
            fi
            [[ "$current" =~ ^[0-9]+$ ]] || current=0
            (( current < limit )) && printf '%s\n' "$((limit - current))" || printf '1\n'
        else
            awk '/^MemAvailable:/ { printf "%.0f\n", $2 * 1024; exit }' /proc/meminfo
        fi
    elif [[ -r /sys/fs/cgroup/memory/memory.limit_in_bytes ]]; then
        local limit current host_memory
        read -r limit < /sys/fs/cgroup/memory/memory.limit_in_bytes
        current=0
        [[ ! -r /sys/fs/cgroup/memory/memory.usage_in_bytes ]] \
            || read -r current < /sys/fs/cgroup/memory/memory.usage_in_bytes
        if [[ "$limit" =~ ^[0-9]+$ && "$current" =~ ^[0-9]+$ && "$current" -lt "$limit" ]]; then
            host_memory="$(awk '/^MemAvailable:/ { printf "%.0f\n", $2 * 1024; exit }' /proc/meminfo)"
            if [[ "$host_memory" =~ ^[1-9][0-9]*$ ]]; then
                local remaining=$((limit - current))
                if (( remaining > host_memory )); then
                    remaining="$host_memory"
                fi
                printf '%s\n' "$remaining"
            else
                printf '1\n'
            fi
        else
            printf '1\n'
        fi
    else
        awk '/^MemAvailable:/ { printf "%.0f\n", $2 * 1024; exit }' /proc/meminfo
    fi
}

if [[ ! "$JOBS" =~ ^[1-9][0-9]*$ ]]; then
    echo "error: --jobs must be a positive integer" >&2
    exit 2
fi

if [[ -n "${CI:-}" && "${SOUNIO_TEST_JOBS_DYNAMIC:-1}" != "0" ]]; then
    JOBS_CAP="${SOUNIO_TEST_JOBS_CAP:-8}"
    if [[ ! "$JOBS_CAP" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: SOUNIO_TEST_JOBS_CAP must be a positive integer" >&2
        exit 2
    fi
    CPU_COUNT="$(available_cpus)"
    MEMORY_BYTES="$(available_memory_bytes)"
    if [[ ! "$CPU_COUNT" =~ ^[1-9][0-9]*$ || ! "$MEMORY_BYTES" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: could not determine positive CPU and memory limits for dynamic test jobs" >&2
        exit 2
    fi
    MEMORY_JOBS=$((MEMORY_BYTES / (2 * 1024 * 1024 * 1024)))
    (( MEMORY_JOBS > 0 )) || MEMORY_JOBS=1
    SCALED_JOBS=$((2 * CPU_COUNT))
    (( SCALED_JOBS > MEMORY_JOBS )) && SCALED_JOBS="$MEMORY_JOBS"
    (( SCALED_JOBS > JOBS_CAP )) && SCALED_JOBS="$JOBS_CAP"
    if (( JOBS_CLI_SET == 1 && JOBS > SCALED_JOBS )); then
        SCALED_JOBS="$JOBS"
    fi
    JOBS="$SCALED_JOBS"
fi

# Test counters
PASS=0
FAIL=0
SKIP=0
KNOWN_FAILURE=0
XPAS=0
XPAS_LIST=""
FLAKY=0
VACUOUS_KNOWN=0
VACUOUS_STALE=""
ERRORS=""

# Vacuous-expect-stdout/error-pattern baseline. The //@ expect-stdout: / //@
# error-pattern: extraction below used to quote the whole `=~` pattern, which
# makes bash treat it as a literal string instead of a regex, so the capture
# group never captured and every such assertion matched vacuously (an empty
# expected string always matches). Fixing the extraction (see the comment at
# the expect_stdout/error_patterns parse loop) makes every test whose
# annotation was actually wrong fail for real, for the first time -- these are
# PRE-EXISTING wrong annotations, not regressions caused by the fix. Mirrors
# scripts/ci/madaros_corpus_regression_gate.sh: compare the failure LIST
# against a checked-in baseline (tests/vacuous_expect_baseline.txt) and
# tolerate only entries already listed there, so the fix can land without
# turning the required `full-test-suite` CI job red. Unlike
# the per-engine failure manifest, this baseline is always active (not gated to
# --format junit with no filter) so it also covers local/manual runs.
#
# Regenerate: SOUNIO_VACUOUS_BASELINE_REFRESH=1 bash scripts/run_sio_test_suite.sh
VACUOUS_BASELINE_FILE="$ROOT_DIR/tests/vacuous_expect_baseline.txt"
VACUOUS_REFRESH="${SOUNIO_VACUOUS_BASELINE_REFRESH:-0}"
declare -A VACUOUS_BASELINE_MAP=()
if [[ "$VACUOUS_REFRESH" != "1" && -f "$VACUOUS_BASELINE_FILE" ]]; then
    while IFS= read -r line; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue
        VACUOUS_BASELINE_MAP["$line"]=1
    done < "$VACUOUS_BASELINE_FILE"
fi

# JUnit XML output file
JUNIT_FILE="${SOUNIO_TEST_JUNIT_FILE:-$ROOT_DIR/test-results.xml}"

# Temporary directory for parallel execution results
TMPDIR="${TMPDIR:-/tmp}"
TEST_TMP=$(mktemp -d "$TMPDIR/sounio-test-XXXXXX")
if [[ -z "${SOUNIO_TEST_PRESERVE_JSON:-}" ]]; then
    trap "rm -rf $TEST_TMP" EXIT
fi
if [[ -n "${SOUNIO_TEST_RESULTS_DIR:-}" ]]; then
    mkdir -p "$SOUNIO_TEST_RESULTS_DIR"
fi

test_matches_filter() {
    local basename="$1"
    case "$FILTER_MODE" in
        contains)
            [[ -z "$FILTER" || "$basename" == *"$FILTER"* ]]
            ;;
        prefix)
            [[ -z "$FILTER" || "$basename" == "$FILTER"* ]]
            ;;
        exact)
            [[ -z "$FILTER" || "$basename" == "$FILTER" ]]
            ;;
        *)
            echo "error: unknown filter mode: $FILTER_MODE" >&2
            return 2
            ;;
    esac
}

# Does a manifest pin (path|reason) cover this failure?
#   known_failure_reason_matches <reason> <test_output> <first_diag>
# A reason that starts with "error" pins a diagnostic. It must occur in the
# first `^error` line the compiler printed, and must not end in the middle of a
# number there: a pin "at lib.sio:61" does not match "at lib.sio:614". Matching
# it anywhere in test_output let the 160-character tail of a run failure keep
# the old diagnostic while a new, earlier error came first, so a regression
# read as the known failure. Any other reason (a timeout, a program's own
# output marker) is still looked for in the whole test_output.
known_failure_reason_matches() {
    local reason="$1" out="$2" diag="$3"
    if [[ "$reason" == error* ]]; then
        local rest="$diag"
        while [[ "$rest" == *"$reason"* ]]; do
            rest="${rest#*"$reason"}"
            [[ "$rest" =~ ^[0-9] ]] || return 0
        done
        return 1
    fi
    grep -qF -- "$reason" <<<"$out"
}

# JSON is also consumed by the ontology harness. Use the same encoder for
# early skips, annotation errors, and executed tests.
write_result() {
    python3 - "$basename" "$rel_file" "$idx" "$@" > "$output_file" <<'PYRESULT'
import json
import sys

name, path, idx, status, message, *details = sys.argv[1:]
record = dict(status=status, name=name, relfile=path, idx=int(idx))
if status == "skip":
    record["reason"] = message
else:
    category, duration, witness = details or ["fail", "0", ""]
    record.update(category=category, time=int(duration), output=message)
    if witness:
        record["agent_witness"] = json.loads(witness)
print(json.dumps(record, separators=(",", ":")))
PYRESULT
}

# Function to run a single test
_run_test_case() {
    local file="$1"
    local idx="$2"
    local output_file="$TEST_TMP/result_$idx.json"
    local basename
    basename="$(basename "$file")"
    local rel_file="${file#$ROOT_DIR/}"
    
    local is_run_pass=false
    local is_compile_fail=false
    local is_typecheck_fail=false
    local is_ignored=false
    local is_check_only=false
    local is_known_failure=false
    local is_flaky=false
    local is_vacuous_baseline=false
    local timeout_val=30
    local skip_if=""
    local requires=""
    local check_target="${SOUNIO_TEST_TARGET:-}"
    local known_reason=""
    local unknown_expect=""
    # //@ xfail-expect: / //@ xfail-exit: pin HOW a //@ known-failure fails,
    # in every mode (filtered or not, manifest loaded or not). See the
    # enforcement block after the run for the contract.
    local -a xfail_expect=()
    local xfail_exit=""
    local xfail_error=""
    local raw_exit=""
    local inline_known_failure=false
    local active_inline_failure=false
    
    # Parse annotations
    while IFS= read -r line; do
        if [[ ! "$line" =~ ^[[:space:]]*//@\  && ! "$line" =~ ^[[:space:]]*//([[:space:]]|$) && ! "$line" =~ ^[[:space:]]*$ ]]; then
            break
        fi
        # Only a line that STARTS with `//@ ` is an annotation. The case arms
        # below match by substring, so without this a header comment that
        # merely mentions one -- "The engine-forcing //@ ignore is removed",
        # "Deliberately no `//@ requires: gpu`" -- was read as that annotation
        # (measured 2026-10-06: it ignored ffi_system_exec.sio and overwrote
        # gpu_kernel_lane_loop.sio's `requires: madaros`).
        [[ "$line" =~ ^[[:space:]]*//@\  ]] || continue
        # Fail closed on invented stdout assertions. `expect-stdout-contains`
        # was silently ignored because the harness only extracted
        # `expect-stdout:`; the same hole would swallow `expected-output` or
        # `expect-stdout-has`. Key extraction is identifier-only; the payload
        # is still read by parameter expansion below (the vacuous-regex bug).
        local expect_line="${line%"${line##*[![:space:]]}"}"
        expect_line="${expect_line#"${expect_line%%[![:space:]]*}"}"
        expect_line="${expect_line%$'\r'}"
        if [[ "$expect_line" == "//@ expect"* || "$expect_line" == "//@ expected"* ]]; then
            local expect_key="${expect_line#//@ }"
            expect_key="${expect_key%%:*}"
            expect_key="${expect_key%% *}"
            case "$expect_key" in
                expect-stdout|expect-stdout-contains) ;;
                *)
                    if [[ -z "$unknown_expect" ]]; then
                        unknown_expect="$expect_key"
                    fi
                    ;;
            esac
        fi
        case "$line" in
            *"//@ run-pass"*) is_run_pass=true ;;
            *"//@ compile-fail"*) is_compile_fail=true ;;
            *"//@ typecheck-fail"*) is_typecheck_fail=true ;;
            *"//@ check-target: "*) check_target="${expect_line#*//@ check-target: }" ;;
            *"//@ ignore"*) is_ignored=true ;;
            *"//@ check-only"*) is_check_only=true ;;
            *"//@ xfail-expect:"*)
                if [[ "$line" =~ xfail-expect:[[:space:]]*(.*[^[:space:]])[[:space:]]*$ ]]; then
                    xfail_expect+=("${BASH_REMATCH[1]%$'\r'}")
                else
                    xfail_error="${xfail_error:-empty //@ xfail-expect: pattern}"
                fi
                ;;
            *"//@ xfail-exit:"*)
                # A process status is 0-255. Anything else could never match,
                # so it would read as a pin while pinning nothing: refuse it.
                # Canonicalised (base 10, no leading zeros) for the comparison.
                if [[ "$line" =~ xfail-exit:[[:space:]]*([0-9]{1,3})[[:space:]]*$ ]] && ((10#${BASH_REMATCH[1]} <= 255)); then
                    xfail_exit="$((10#${BASH_REMATCH[1]}))"
                else
                    xfail_error="${xfail_error:-//@ xfail-exit: needs one exit code in 0-255}"
                fi
                ;;
            *"//@ known-failure-"*)
                case "${line%%:*}" in
                    *"//@ known-failure-lean_single"|*"//@ known-failure-madaros")
                        inline_known_failure=true
                        if [[ "$line" != *": "* || -z "${line#*: }" ]]; then
                            xfail_error="scoped known-failure requires a reason"
                        elif [[ "$suite_engine" != lean_single && "$suite_engine" != madaros ]]; then
                            xfail_error="cannot identify compiler for scoped known-failure"
                        elif [[ "${line%%:*}" == *"//@ known-failure-$suite_engine" ]]; then
                            is_known_failure=true
                            active_inline_failure=true
                            known_reason="${line#*: }"
                        fi
                        ;;
                    *) xfail_error="unknown known-failure engine: ${line%%:*}" ;;
                esac
                ;;
            *"//@ known-failure"*) 
                is_known_failure=true
                inline_known_failure=true
                active_inline_failure=true
                if [[ "$line" =~ known-failure:[[:space:]]*(.+) ]]; then
                    known_reason="${BASH_REMATCH[1]}"
                fi
                ;;
            *"//@ flaky"*) is_flaky=true ;;
            *"//@ timeout"*) 
                if [[ "$line" =~ ([0-9]+) ]]; then
                    timeout_val="${BASH_REMATCH[1]}"
                fi
                ;;
            *"//@ skip-if"*)
                if [[ "$line" =~ skip-if:[[:space:]]*(.+) ]]; then
                    skip_if="${BASH_REMATCH[1]}"
                fi
                ;;
            *"//@ requires"*)
                if [[ "$line" =~ requires:[[:space:]]*(.+) ]]; then
                    requires="${BASH_REMATCH[1]}"
                fi
                ;;
        esac
    done < "$file"

    # The native wrapper reads SOUNIO_TEST_TARGET. The Madaros CLI takes argv.
    local -a check_args=()
    if [[ -n "$check_target" && "$suite_engine" == madaros &&
          ( "$SOUC_BIN" -ef "$ROOT_DIR/bin/souc" || "$SOUC_BIN" -ef "$ROOT_DIR/bin/madaros" ) ]]; then
        check_args=(--target "$check_target")
    fi

    if [[ -n "${KNOWN_FAILURE_MAP[$rel_file]:-}" ]]; then
        is_known_failure=true
        known_reason="${known_reason:-hardened diagnostics blocker manifest}"
    fi

    # See the VACUOUS_BASELINE_MAP loading comment above. Membership is
    # recorded regardless of exit code, same as is_known_failure -- whether it
    # counts as a tolerated failure (vxfail) or a "now passes, shrink the
    # baseline" notice (vxpas) is decided once exit_code is known below.
    if [[ "$VACUOUS_REFRESH" != "1" && -n "${VACUOUS_BASELINE_MAP[$rel_file]:-}" ]]; then
        is_vacuous_baseline=true
    fi

    # Check filter
    if ! test_matches_filter "$basename"; then
        return
    fi

    if [[ -n "$unknown_expect" ]]; then
        write_result fail "unknown annotation: $unknown_expect (expected: expect-stdout|expect-stdout-contains)"
        return
    fi

    # An xfail pin is a claim about a declared known failure. Malformed, or
    # stranded on a test that declares no known failure, it would pin nothing,
    # so refuse it instead of letting it read as protection.
    if [[ -z "$xfail_error" ]] && ! $inline_known_failure && { ((${#xfail_expect[@]} > 0)) || [[ -n "$xfail_exit" ]]; }; then
        xfail_error="//@ xfail-expect/xfail-exit without an inline //@ known-failure"
    fi
    if [[ -n "$xfail_error" ]]; then
        write_result fail "bad xfail pin: $xfail_error"
        return
    fi
    
    # Check ignored
    if $is_ignored; then
        write_result skip "ignored"
        return
    fi
    
    # Check skip-if
    if [[ -n "$skip_if" ]]; then
        case "$skip_if" in
            no-gpu) [[ -z "${SOUNIO_GPU_AVAILABLE:-}" ]] && { write_result skip "skip-if:no-gpu"; return; } ;;
            no-llvm) [[ -z "${SOUNIO_LLVM_AVAILABLE:-}" ]] && { write_result skip "skip-if:no-llvm"; return; } ;;
            ci-only) [[ -n "${CI:-}" ]] && { write_result skip "skip-if:ci-only"; return; } ;;
            # An unrecognized skip-if value must not fall through silently: that
            # would let a typo (e.g. `no-gpu` misspelled) run the test unguarded
            # while the annotation reads as if it were gating something -- the
            # same "guard that asserts nothing" defect this file exists to remove.
            *)
                write_result fail "unknown skip-if: $skip_if (expected: no-gpu|no-llvm|ci-only)"
                return
                ;;
        esac
    fi

    # Check requires
    if [[ -n "$requires" ]]; then
        case "$requires" in
            gpu) [[ -z "${SOUNIO_GPU_AVAILABLE:-}" ]] && { write_result skip "requires:gpu"; return; } ;;
            llvm) [[ -z "${SOUNIO_LLVM_AVAILABLE:-}" ]] && { write_result skip "requires:llvm"; return; } ;;
            madaros|lean_single)
                # Opaque subcommand wrappers can run common tests, but cannot
                # establish either coverage or inapplicability for a family.
                if [[ "$suite_engine" == explicit ]]; then
                    write_result fail "cannot identify compiler for requires:$requires"
                    return
                fi
                if [[ "$suite_engine" != "$requires" ]]; then
                    write_result skip "requires:$requires"
                    return
                fi
                ;;
            # `requires: slow` — tests that legitimately need minutes, not
            # seconds (full GRI-Mech kinetics integrations, PINN training
            # loops, a Lyapunov spectrum). The default Full Test Suite job
            # runs on a shared GHA runner where these routinely exceed their
            # own generous `//@ timeout:` -- not because they are wrong, but
            # because they are slow. Skipped unless SOUNIO_SLOW_TESTS_AVAILABLE
            # is set; the nightly slow-lane job sets it, with a much larger
            # job timeout budget.
            slow) [[ -z "${SOUNIO_SLOW_TESTS_AVAILABLE:-}" ]] && { write_result skip "requires:slow"; return; } ;;
            # `requires: vendor-material` — the test reads third-party material
            # (vendor PDFs, datafiles) that the repository cannot carry, named one
            # path per line in its `.args` sidecar (repo-relative or absolute).
            # Skipped, naming the first missing path, unless every path exists;
            # then the header's mode (check-only) applies, and
            # scripts/ci/pireus_argv_tests_gate.sh runs it with that argv. A
            # missing sidecar is a test-authoring error, not a skip (#2820).
            vendor-material)
                local vm_args="${file}.args"
                if [[ ! -f "$vm_args" ]]; then
                    write_result fail "requires: vendor-material but no .args sidecar names the material"
                    return
                fi
                local vm_missing="" vm_line vm_path
                while IFS= read -r vm_line || [[ -n "$vm_line" ]]; do
                    [[ -z "$vm_line" ]] && continue
                    vm_path="$vm_line"; [[ "$vm_path" == /* ]] || vm_path="$ROOT_DIR/$vm_path"
                    if [[ ! -e "$vm_path" ]]; then vm_missing="$vm_line"; break; fi
                done < "$vm_args"
                if [[ -n "$vm_missing" ]]; then
                    write_result skip "requires:vendor-material (missing $vm_missing)"
                    return
                fi
                ;;
            # An unrecognized requires value must not fall through silently: a typo
            # (e.g. `requires: madros`) would otherwise run the test against
            # whatever engine is present instead of being gated as intended, with
            # the annotation asserting nothing -- indistinguishable from the
            # vacuous-match defect this PR exists to remove.
            *)
                write_result fail "unknown requires: $requires (expected: gpu|llvm|madaros|lean_single|slow|vendor-material)"
                return
                ;;
        esac
    fi
    
    # Skip tests with no annotation
    if ! $is_run_pass && ! $is_compile_fail && ! $is_check_only && ! $is_typecheck_fail; then
        write_result skip "no-annotation"
        return
    fi
    
    # Read expected patterns
    local expect_stdout=()
    local expect_stdout_contains=()
    local error_patterns=()
    local madaros_patterns=() lean_single_patterns=()
    while IFS= read -r line; do
        if [[ ! "$line" =~ ^[[:space:]]*//@\  && ! "$line" =~ ^[[:space:]]*//([[:space:]]|$) && ! "$line" =~ ^[[:space:]]*$ ]]; then
            break
        fi
        # Extraction by parameter expansion, not regex: the pattern that
        # follows "//@ expect-stdout: " / "//@ error-pattern: " often contains
        # regex metacharacters (`[`, `(`, ...), and quoting the whole =~
        # pattern (as this used to) makes bash treat it as a literal string
        # instead of a regex, so the capture group never captures and
        # BASH_REMATCH[1] is always empty -- every expect-stdout/error-pattern
        # assertion then matched vacuously. Parameter expansion has no
        # metacharacter class to get this wrong for either annotation.
        if [[ "$line" == "//@ expect-stdout: "* ]]; then
            expect_stdout+=("${line#*//@ expect-stdout: }")
        fi
        if [[ "$line" == "//@ expect-stdout-contains: "* ]]; then
            expect_stdout_contains+=("${line#*//@ expect-stdout-contains: }")
        fi
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%$'\r'}"
        if [[ "$line" == "//@ error-pattern"* ]]; then
            local pattern="${line#*: }"
            if [[ "$pattern" == "$line" || -z "${pattern//[[:space:]]/}" ]]; then
                write_result fail "malformed diagnostic assertion: $line"
                return
            fi
            case "${line%%:*}" in
                "//@ error-pattern") error_patterns+=("$pattern") ;;
                "//@ error-pattern-madaros") madaros_patterns+=("$pattern") ;;
                "//@ error-pattern-lean_single") lean_single_patterns+=("$pattern") ;;
                *) write_result fail "unknown diagnostic assertion: ${line%%:*}"; return ;;
            esac
        fi
    done < "$file"

    if ((${#madaros_patterns[@]} + ${#lean_single_patterns[@]} > 0)); then
        case "$suite_engine" in
            madaros) error_patterns+=("${madaros_patterns[@]}") ;;
            lean_single) error_patterns+=("${lean_single_patterns[@]}") ;;
            *) write_result fail "cannot identify compiler for engine-specific diagnostic assertions"; return ;;
        esac
        if ((${#madaros_patterns[@]} == 0 || ${#lean_single_patterns[@]} == 0)); then
            write_result fail "engine-specific diagnostic assertions must cover both Madaros and lean_single"
            return
        fi
    fi

    # Keep byte-frozen historical sources intact while declaring their bounded
    # execution budget. A malformed sidecar is a failure, never a skip.
    if [[ -f "${file}.timeout" ]]; then
        local configured_timeout
        configured_timeout=$(cat "${file}.timeout")
        if [[ ! "$configured_timeout" =~ ^[1-9][0-9]{0,3}$ ]] || (( configured_timeout > 3600 )); then
            write_result fail "invalid timeout sidecar (expected 1..3600 seconds)"
            return
        fi
        timeout_val="$configured_timeout"
    fi

    # Keep resource-heavy fixtures byte-identical and isolate the setting
    # to this worker. Never claim a reservation the OS refused to grant.
    if [[ "$suite_engine" == madaros && -f "$file.madaros-stack-kib" ]]; then
        local stack_kib
        stack_kib=$(< "$file.madaros-stack-kib")
        if [[ ! "$stack_kib" =~ ^[1-9][0-9]{5,6}$ ]] || (( stack_kib < 524288 || stack_kib > 1048576 )); then
            write_result fail "invalid Madaros stack sidecar (expected 524288..1048576 KiB)"
            return
        fi
        if [[ -z "${MADAROS_STACK_KB:-}" ]]; then
            if ! ulimit -Ss "$stack_kib" 2>/dev/null; then
                write_result fail "cannot reserve $stack_kib KiB of Madaros stack"
                return
            fi
            local -x MADAROS_STACK_KB="$stack_kib"
        fi
    fi

    # Execute test
    local output=""
    local stdout_file=""
    local exit_code=0
    local test_output=""
    local first_diag=""
    local start_time end_time
    
    start_time=$(date +%s)
    
    if $is_run_pass || $is_check_only; then
        if $is_check_only; then
            output=$(SOUNIO_TEST_TARGET="$check_target" timeout "$timeout_val" "$SOUC_BIN" check "$file" "${check_args[@]}" 2>&1) || exit_code=$?
            raw_exit=$exit_code
            if [[ $exit_code -eq 124 ]]; then
                test_output="check timed out after ${timeout_val}s"
            elif [[ $exit_code -ne 0 ]]; then
                test_output="check exited $exit_code"
                # Keep the first diagnostic line too (bounded): "check exited 1"
                # alone let a manifest pin accept ANY rc=1 refusal, not the one
                # it was audited for.
                first_diag="$(grep -m1 -E "^error" <<<"$output" || true)"
                if [[ -n "$first_diag" ]]; then
                    test_output="$test_output | ${first_diag:0:200}"
                fi
            fi
        else
            local run_args=()
            if [[ -f "${file}.args" ]]; then
                mapfile -t run_args < "${file}.args"
                run_args=(-- "${run_args[@]}")
            fi
            if (( ${#expect_stdout[@]} || ${#expect_stdout_contains[@]} )); then
                # Keep the combined transcript for diagnostics and xfail, but
                # only match program stdout. pipefail retains the run status.
                stdout_file="$TEST_TMP/stdout_$idx"
                output=$({
                    SOUNIO_RUN_PROGRAM_STDOUT_ONLY=1 timeout "$timeout_val" "$SOUC_BIN" run "$file" "${run_args[@]}" |
                        tee "$stdout_file"
                } 2>&1) || exit_code=$?
            else
                output=$(timeout "$timeout_val" "$SOUC_BIN" run "$file" "${run_args[@]}" 2>&1) || exit_code=$?
            fi
            raw_exit=$exit_code
            if [[ $exit_code -eq 124 ]]; then
                test_output="run timed out after ${timeout_val}s"
            elif [[ $exit_code -ne 0 ]]; then
                # Keep the numeric verdict AND a snippet of compiler/program
                # output. "run exited 1" alone hid compile-fail vs main().
                # No pipeline: pipefail + head -c would fail on long output.
                raw="${output//$'\n'/ | }"
                if ((${#raw} > 160)); then
                    snippet="${raw: -160}"
                else
                    snippet="$raw"
                fi
                test_output="run exited $exit_code"
                # First diagnostic line (bounded), as for check-only above: the
                # 160-character tail can end on a later error or a warning.
                first_diag="$(grep -m1 -E "^error" <<<"$output" || true)"
                if [[ -n "$first_diag" ]]; then
                    test_output="$test_output | ${first_diag:0:200}"
                fi
                if [[ -n "$snippet" ]]; then
                    test_output="$test_output | $snippet"
                fi
            fi
        fi
        
        # Check expected stdout patterns.
        #
        # PIPEFAIL RULE (2026-08-17): never feed a captured string to a
        # verdict-carrying `grep -q` through `echo "$x" | grep -q ...`.
        # `grep -q` exits on first match and closes the pipe; under
        # `set -o pipefail` an `echo` still flushing a large output then
        # fails the whole pipeline (CI log 2026-08-16 21:40:49: "line 434:
        # echo: write error: Broken pipe", in the same run as a "missing
        # error" flake), and `if ! ...` reads that as the pattern being
        # absent. The here-string form has no writer process to lose writes.
        # Guarded by scripts/ci/sigpipe_hygiene_gate.sh.
        if [[ $exit_code -eq 0 ]]; then
            local stdout="$output"
            if [[ -n "$stdout_file" ]]; then
                stdout=$(<"$stdout_file")
            fi
            for pattern in "${expect_stdout[@]}"; do
                if ! grep -qF -- "$pattern" <<<"$stdout"; then
                    exit_code=1
                    test_output="missing stdout: $pattern"
                    break
                fi
            done
            if [[ $exit_code -eq 0 ]]; then
                for pattern in "${expect_stdout_contains[@]}"; do
                    if ! grep -qF -- "$pattern" <<<"$stdout"; then
                        exit_code=1
                        test_output="missing stdout contains: $pattern"
                        break
                    fi
                done
            fi
        fi
        
    elif $is_compile_fail; then
        local tmp_out
        local compile_exit_code=0
        local check_error_patterns=false
        tmp_out="$(mktemp "$TEST_TMP/sounio-cf-XXXXXX")"
        output=$(timeout "$timeout_val" "$SOUC_BIN" compile "$file" -o "$tmp_out" 2>&1) || compile_exit_code=$?
        raw_exit=$compile_exit_code
        rm -f "$tmp_out"

        if [[ $compile_exit_code -eq 124 ]]; then
            test_output="compile timed out after ${timeout_val}s"
            exit_code=1
        # Shells encode signal termination as 128 + signal. A crash is never
        # a valid compile-fail rejection, even when its output matches.
        elif [[ $compile_exit_code -ge 128 && $compile_exit_code -le 192 ]]; then
            local signal_num=$((compile_exit_code - 128))
            test_output="compile terminated by signal ${signal_num} (exit ${compile_exit_code})"
            exit_code=1
        elif [[ $compile_exit_code -ge 125 && $compile_exit_code -le 127 ]]; then
            test_output="compile harness exited ${compile_exit_code}"
            exit_code=1
        elif [[ $compile_exit_code -eq 0 ]] && grep -qF "typecheck: failed" <<<"$output"; then
            check_error_patterns=true
            exit_code=0
        elif [[ $compile_exit_code -eq 0 ]]; then
            test_output="expected compile failure but passed"
            exit_code=1
        else
            check_error_patterns=true
            exit_code=0
        fi

        if $check_error_patterns; then
            for pattern in "${error_patterns[@]}"; do
                if ! grep -qiF -- "$pattern" <<<"$output"; then
                    exit_code=1
                    test_output="missing error: $pattern"
                    break
                fi
            done
        fi
    elif $is_typecheck_fail; then
        # Proof-carrying tests: the illegal inference must be rejected by the
        # TYPE CHECKER (`souc check`), and the reason MUST be pinned via
        # //@ error-pattern. Running `check` (not `compile`) is deliberate:
        # `check` runs the boundary-preserving visibility/type pass, whereas
        # `compile` can "pass" on unrelated backend / missing-main failures
        # without ever exercising the guarantee (see audit 2026-07-24).
        output=$(SOUNIO_TEST_TARGET="$check_target" timeout "$timeout_val" "$SOUC_BIN" check "$file" "${check_args[@]}" 2>&1) || exit_code=$?
        raw_exit=$exit_code
        if [[ $exit_code -eq 124 ]]; then
            test_output="check timed out after ${timeout_val}s"
        elif [[ $exit_code -eq 0 ]]; then
            test_output="expected typecheck failure but passed"
            exit_code=1
        else
            exit_code=0  # nonzero check exit == the expected rejection
            # A typecheck-fail test MUST pin the reason; no error-pattern is vacuous.
            if [[ ${#error_patterns[@]} -eq 0 ]]; then
                exit_code=1
                test_output="typecheck-fail requires //@ error-pattern to pin the diagnostic"
            else
                for pattern in "${error_patterns[@]}"; do
                    if ! grep -qiF -- "$pattern" <<<"$output"; then
                        exit_code=1
                        test_output="missing error: $pattern"
                        break
                    fi
                done
            fi
        fi
    fi

    end_time=$(date +%s)
    local duration=$((end_time - start_time))

    # A manifest entry that pinned its failure mode (path|substring) only covers a
    # failure whose test_output matches; anything else is a fresh fail, not a repeat
    # of the audited one. Checked here, before is_known_failure is consulted below,
    # so unmatched entries fall straight through to the ordinary fail path.
    if $is_known_failure && [[ $exit_code -ne 0 ]]; then
        expected_reason="${KNOWN_FAILURE_REASON_MAP[$rel_file]:-}"
        if [[ -n "$expected_reason" ]] && ! known_failure_reason_matches "$expected_reason" "$test_output" "$first_diag"; then
            is_known_failure=false
            test_output="known-failure reason mismatch: expected '$expected_reason', got: $test_output"
        fi
    fi

    # Inline xfail pins (//@ xfail-expect: TEXT, repeatable; //@ xfail-exit: N).
    # Unlike the manifest pin above, these are read from the test itself and
    # enforced in every mode, including --filter runs where the manifest is not
    # loaded. A declared known failure counts as xfail only if it fails THE
    # DECLARED WAY: the raw exit code of the souc invocation equals N (124 = the
    # harness timeout) and every TEXT occurs in the full compiler/program output.
    # Only for a timeout (raw exit 124, when souc printed nothing final) is the
    # harness verdict searched too; otherwise a pin could match text the harness
    # wrote itself ("run exited 139", "missing stdout: ..."). A crash, a
    # different exit code or a different failure message is a fresh FAIL; a
    # pass is still XPAS.
    if $is_known_failure && $active_inline_failure && [[ $exit_code -ne 0 ]] && { ((${#xfail_expect[@]} > 0)) || [[ -n "$xfail_exit" ]]; }; then
        local xfail_mismatch=""
        if [[ -n "$xfail_exit" && "$raw_exit" != "$xfail_exit" ]]; then
            xfail_mismatch="exit ${raw_exit:-none}, expected $xfail_exit"
        fi
        if [[ -z "$xfail_mismatch" ]]; then
            local xfail_haystack="$output"
            if [[ "$raw_exit" == "124" ]]; then
                xfail_haystack="$output"$'\n'"$test_output"
            fi
            local xfail_pat
            for xfail_pat in "${xfail_expect[@]}"; do
                if ! grep -qF -- "$xfail_pat" <<<"$xfail_haystack"; then
                    xfail_mismatch="missing '$xfail_pat'"
                    break
                fi
            done
        fi
        if [[ -n "$xfail_mismatch" ]]; then
            is_known_failure=false
            test_output="known-failure expectation mismatch ($xfail_mismatch), got: $test_output"
        fi
    fi

    # Determine final status
    local status=""
    local category=""

    if [[ $exit_code -eq 0 ]]; then
        if $is_known_failure; then
            status="xpas"
            category="known-failure"
        elif $is_vacuous_baseline; then
            status="vxpas"
            category="vacuous-baseline"
        elif $is_flaky; then
            status="pass"
            category="flaky"
        else
            status="pass"
            category="pass"
        fi
    else
        if $is_known_failure; then
            status="xfail"
            category="known-failure"
        elif $is_vacuous_baseline; then
            status="vxfail"
            category="vacuous-baseline"
        elif $is_flaky; then
            status="fail"
            category="flaky"
        else
            status="fail"
            category="fail"
        fi
    fi

    # Parse agent witness from raw output (if present)
    local agent_witness=""
    agent_witness=$(echo "$output" | sed -n 's/^agent_witness=//p' | head -n 1)

    local summary
    summary=$(printf '%s' "$test_output" | tr '\n' ' ' | tr -s ' ')
    write_result "$status" "${summary:0:200}" "$category" "$duration" "$agent_witness"
    if [[ -n "${SOUNIO_TEST_RESULTS_DIR:-}" ]]; then
        printf '%s\n' "$output" > "$SOUNIO_TEST_RESULTS_DIR/result_$idx.log"
        cp "$output_file" "$SOUNIO_TEST_RESULTS_DIR/"
    fi
}

source "$ROOT_DIR/scripts/dev/sio_test_case.sh"

# Collect all test files
TEST_FILES=()
TEST_LIST_HEADER_MODE=""
TEST_LIST_HEADER_FILTER=""
if [[ -n "$TEST_LIST_FILE" ]]; then
    if [[ ! -f "$TEST_LIST_FILE" ]]; then
        echo "error: --test-list file not found: $TEST_LIST_FILE" >&2
        exit 2
    fi
    while IFS= read -r f; do
        if [[ "$f" == "# sounio-test-list"$'\t'* ]]; then
            IFS=$'\t' read -r _ TEST_LIST_HEADER_MODE TEST_LIST_HEADER_FILTER <<< "$f"
            continue
        fi
        f="${f%%#*}"
        f="${f#"${f%%[![:space:]]*}"}"
        f="${f%"${f##*[![:space:]]}"}"
        [[ -z "$f" ]] && continue
        if [[ "$f" != /* ]]; then
            f="$ROOT_DIR/$f"
        fi
        if [[ ! -f "$f" ]]; then
            echo "error: --test-list entry not found: $f" >&2
            exit 2
        fi
        TEST_FILES+=("$f")
    done <"$TEST_LIST_FILE"
else
    for f in "$ROOT_DIR"/tests/run-pass/*.sio; do
        [[ -f "$f" ]] && TEST_FILES+=("$f")
    done
    for f in "$ROOT_DIR"/tests/compile-fail/*.sio; do
        [[ -f "$f" ]] && TEST_FILES+=("$f")
    done
    for f in "$ROOT_DIR"/tests/ui/type/*.sio "$ROOT_DIR"/tests/ui/effect/*.sio "$ROOT_DIR"/tests/ui/ownership/*.sio "$ROOT_DIR"/tests/ui/resolve/*.sio "$ROOT_DIR"/tests/ui/module/*.sio "$ROOT_DIR"/tests/ui/pattern/*.sio; do
        [[ -f "$f" ]] && TEST_FILES+=("$f")
    done
    for f in "$ROOT_DIR"/tests/stdlib/*/test_*.sio; do
        [[ -f "$f" ]] && TEST_FILES+=("$f")
    done
    for f in "$ROOT_DIR"/tests/gpu/*.sio; do
        [[ -f "$f" ]] && TEST_FILES+=("$f")
    done
    # Self-hosted compiler tests (e.g. tests/self-hosted/gen_fano_raw_kernel.sio).
    # Single level, same as every glob above. These were invisible to the suite
    # because this list never scanned the directory, so a CI run measured
    # nothing about them while reporting green. Additive: the globs above are
    # untouched, and the [[ -f ]] guard makes an absent directory select
    # nothing rather than fail (same contract as the globs above). Tests here
    # are gated by their own annotations like every other fixture -- a
    # `//@ requires: madaros` header is enforced by run_test, so these run
    # only on Madaros and skip elsewhere.
    for f in "$ROOT_DIR"/tests/self-hosted/*.sio; do
        [[ -f "$f" ]] && TEST_FILES+=("$f")
    done
fi

if [[ -n "$TEST_LIST_HEADER_MODE" ]]; then
    if [[ "$TEST_LIST_HEADER_MODE" != "$FILTER_MODE" || "$TEST_LIST_HEADER_FILTER" != "$FILTER" ]]; then
        echo "error: --test-list filter header does not match active filter" >&2
        echo "  header: mode=$TEST_LIST_HEADER_MODE filter=$TEST_LIST_HEADER_FILTER" >&2
        echo "  active: mode=$FILTER_MODE filter=$FILTER" >&2
        exit 2
    fi
fi

if [[ -n "$TEST_LIST_FILE" && -n "$FILTER" ]]; then
    for f in "${TEST_FILES[@]}"; do
        basename="$(basename "$f")"
        if ! test_matches_filter "$basename"; then
            echo "error: --test-list entry does not match active filter: ${f#$ROOT_DIR/}" >&2
            exit 2
        fi
    done
fi

if [[ "$LIST_TESTS" == "1" ]]; then
    for f in "${TEST_FILES[@]}"; do
        basename="$(basename "$f")"
        test_matches_filter "$basename" || continue
        printf '%s\n' "${f#$ROOT_DIR/}"
    done
    exit 0
fi

# Resolve once for requirements, diagnostics, manifests and stack sidecars.
# Listing above is an inventory operation and must never execute the compiler.
suite_engine="$SOUNIO_ENGINE_KIND"
probe_bin="$SOUNIO_ENGINE_ELF"
if [[ "$(head -c 2 "$probe_bin" 2>/dev/null)" == '#!' ]]; then
    if diagnostic_info=$(timeout 5 "$probe_bin" info 2>&1); then
        # Prefer the underlying ELF: native wrapper modes can be guessed
        # from filenames or overridden by the environment.
        reported_elf=$(sed -n 's/^raw_elf:[[:blank:]]*//p' <<<"$diagnostic_info")
        raw_modes=$(awk '/^raw_mode:/ {print $0}' <<<"$diagnostic_info")
        if [[ -n "$reported_elf" ]]; then probe_bin="$reported_elf"
        elif [[ "$raw_modes" =~ ^raw_mode:[[:blank:]]+modular$ ]]; then suite_engine=madaros
        elif [[ "$raw_modes" =~ ^raw_mode:[[:blank:]]+legacy$ ]]; then suite_engine=lean_single
        fi
    fi
fi
if [[ "$probe_bin" != "$SOUNIO_ENGINE_ELF" || "$(head -c 2 "$probe_bin" 2>/dev/null)" != '#!' ]]; then
    # Both raw CLIs normally exit 1 without arguments. Check even dispatcher
    # candidates: a file named madaros need not be a modular compiler.
    probe_rc=0
    diagnostic_info=$(timeout 5 "$probe_bin" 2>&1) || probe_rc=$?
    case "$probe_rc:$diagnostic_info" in
        [01]:"Madaros v"*) suite_engine=madaros; raw_mode=modular ;;
        [01]:"Usage: mini_native "*) suite_engine=lean_single; raw_mode=legacy ;;
        *) echo "harness: cannot identify compiler: $probe_bin (rc=$probe_rc)" >&2; exit 2 ;;
    esac
    if [[ "$SOUNIO_ENGINE_KIND" != explicit && "$SOUNIO_ENGINE_KIND" != "$suite_engine" ]]; then
        echo "harness: $SOUNIO_ENGINE_KIND route resolved to $suite_engine: $SOUNIO_ENGINE_ELF" >&2
        exit 2
    fi
    if [[ "$SOUC_BIN" -ef "$ROOT_DIR/scripts/ci/souc-native-wrapper.sh" ]]; then
        if [[ "${SOUNIO_SOUC_RAW_MODE:-$raw_mode}" != "$raw_mode" ]]; then
            echo "harness: SOUNIO_SOUC_RAW_MODE=$SOUNIO_SOUC_RAW_MODE conflicts with $suite_engine" >&2
            exit 2
        fi
        # Do not let the native wrapper guess again from the ELF basename.
        export SOUNIO_SOUC_RAW_MODE="$raw_mode"
    fi
fi
if [[ -n "${SOUNIO_MADAROS_AVAILABLE:-}" ]] &&
   [[ "$SOUNIO_MADAROS_AVAILABLE" != 1 || "$suite_engine" != madaros ]]; then
    echo "harness: SOUNIO_MADAROS_AVAILABLE=$SOUNIO_MADAROS_AVAILABLE requires 1 and a verified Madaros compiler (got $suite_engine)" >&2
    exit 2
fi

# Repo-level blocker manifest. This lets CI stay strict about new failures while
# keeping old, audited hardening backlog items visible as xfails instead of noise.
# An entry may pin the failure mode it was audited for with `path|substring`: the
# manifest only launders a failure whose test_output contains that substring, so a
# regression that fails a DIFFERENT way (a new SIGSEGV, a wrong answer) still reports
# as a fresh fail instead of being silently absorbed by an old entry that was about
# something else. Plain `path` entries (most of the file) are unchecked, as before.
KNOWN_FAILURES_FILE="${SOUNIO_TEST_KNOWN_FAILURES_FILE:-}"
declare -A KNOWN_FAILURE_MAP=()
declare -A KNOWN_FAILURE_REASON_MAP=()
if [[ -z "$KNOWN_FAILURES_FILE" && -z "$FILTER" && "$FORMAT" == "junit" ]]; then
    case "$suite_engine" in
        lean_single) KNOWN_FAILURES_FILE="$ROOT_DIR/tests/known_failures/hardened_diagnostics_full_suite.txt" ;;
        madaros) KNOWN_FAILURES_FILE="$ROOT_DIR/tests/known_failures/madaros_diagnostics_full_suite.txt" ;;
    esac
fi
if [[ -n "$KNOWN_FAILURES_FILE" && -f "$KNOWN_FAILURES_FILE" ]]; then
    while IFS= read -r line; do
        line="${line%%#*}"
        line="${line#"${line%%[![:space:]]*}"}"
        line="${line%"${line##*[![:space:]]}"}"
        [[ -z "$line" ]] && continue
        kf_path="$line"; kf_reason=""
        if [[ "$line" == *"|"* ]]; then
            kf_path="${line%%|*}"
            kf_reason="${line#*|}"
            kf_path="${kf_path%"${kf_path##*[![:space:]]}"}"
            kf_reason="${kf_reason#"${kf_reason%%[![:space:]]*}"}"
        fi
        KNOWN_FAILURE_MAP["$kf_path"]=1
        [[ -n "$kf_reason" ]] && KNOWN_FAILURE_REASON_MAP["$kf_path"]="$kf_reason"
    done < "$KNOWN_FAILURES_FILE"
fi

export SOUC_BIN ROOT_DIR FILTER TEST_TMP SOUNIO_STDLIB_PATH CI SOUNIO_GPU_AVAILABLE SOUNIO_LLVM_AVAILABLE

# Header
echo "=== Sounio Test Suite ==="
echo "Using souc: $SOUC_BIN"
echo "Parallel jobs: $JOBS"
if [[ -n "${SOUC_NATIVE_BIN:-}" ]]; then
    echo "Using native backend: $SOUC_NATIVE_BIN"
fi
echo ""

echo "Found ${#TEST_FILES[@]} test files"
echo ""

# Every test that passes the filter must produce exactly one result_*.json:
# each path through run_test after the filter check writes one, and nothing
# else in TEST_TMP does. Counting them here lets the collector prove below
# that the summary is a measurement of this run -- a worker killed before its
# write (OOM under the job cap is the realistic producer) otherwise vanishes
# from the totals, and a dropped failing test is a silent green.
EXPECTED_RESULTS=0
declare -A fixture_groups=()
for f in "${TEST_FILES[@]}"; do
    basename="$(basename "$f")"
    if test_matches_filter "$basename"; then
        ((EXPECTED_RESULTS++))
        if [[ "$suite_engine" == madaros ]]; then
            case "${f#"$ROOT_DIR"/}" in
                tests/run-pass/kl14[bcd]_*.sio|tests/run-pass/dynlink_*.sio|tests/run-pass/sysv_alignment_thunk_witness.sio)
                    fixture_groups[dynlink]=1 ;;
                tests/stdlib/massive/test_platform.sio|tests/stdlib/massive/test_time.sio|tests/stdlib/profile/test_profiler_e2e.sio|tests/stdlib/sync/test_atomic_e2e.sio|tests/stdlib/sync/test_mutex_e2e.sio)
                    fixture_groups[platform]=1 ;;
            esac
        fi
    fi
done

# Build once, before launching any workers. Never skip a test on build failure.
if (( ${#fixture_groups[@]} )); then
    fixture_dir="${SOUNIO_TEST_FIXTURE_DIR:-$TEST_TMP/native-libs}"
    if [[ -z "${SOUNIO_TEST_FIXTURE_DIR:-}" ]]; then
        bash "$ROOT_DIR/scripts/dev/build_suite_fixtures.sh" "$fixture_dir" "${!fixture_groups[@]}" || exit 1
    fi
    export LD_LIBRARY_PATH="$fixture_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

# Run tests in parallel with job limit
job_count=0
idx=0
for f in "${TEST_FILES[@]}"; do
    ((idx++))
    run_test "$f" "$idx" &
    ((job_count++))
    if [[ $job_count -ge $JOBS ]]; then
        wait -n 2>/dev/null || wait
        ((job_count--))
    fi
done
wait

# Collect results
RESULT_FILES=0
UNPARSED=0
python3 - "$TEST_TMP" "$FORMAT" "$JUNIT_FILE" > "$TEST_TMP/summary" <<'PYREPORT' || exit 1
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# XML 1.0 disallows some Unicode codepoints even as character references.
invalid = re.compile(r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
root = ET.Element("testsuites")
suite = ET.SubElement(root, "testsuite", name="sounio-test-suite", errors="0")
report_xml = sys.argv[2] == "junit"
for path in sorted(Path(sys.argv[1]).glob("result_*.json")):
    try:
        result = json.loads(path.read_text())
        if not isinstance(result, dict):
            raise ValueError("expected result object")
    except (ValueError, UnicodeError):
        result = {}
    # NUL-delimited records preserve whitespace and quotes in the shell summary.
    fields = (str(path), *(result.get(key, "") for key in ("status", "name", "output", "reason")))
    for field in fields:
        sys.stdout.buffer.write(field.replace("\0", "\ufffd").encode("utf-8", "replace") + b"\0")
    if not report_xml or not result:
        continue
    name = invalid.sub("\ufffd", result["name"]).removesuffix(".sio")
    case = ET.SubElement(suite, "testcase", name=name, time=str(result.get("time", 0)))
    status = result["status"]
    message = invalid.sub("\ufffd", result.get("output", ""))
    if status == "fail":
        ET.SubElement(case, "failure", message=message)
    elif status == "xpas":
        ET.SubElement(case, "failure", message="stale known-failure: test now passes on this engine")
    elif status == "xfail":
        ET.SubElement(case, "skipped", message="Known failure")
    elif status == "vxfail":
        ET.SubElement(case, "skipped", message="Vacuous-annotation baseline: " + message)
    elif status == "vxpas":
        ET.SubElement(case, "system-out").text = "Vacuous-annotation baseline entry now passes; remove it"
    elif status == "skip":
        ET.SubElement(case, "skipped")
if report_xml:
    suite.set("tests", str(len(suite)))
    suite.set("failures", str(len(suite.findall("testcase/failure"))))
    suite.set("skipped", str(len(suite.findall("testcase/skipped"))))
    ET.indent(root)
    ET.ElementTree(root).write(sys.argv[3], encoding="utf-8", xml_declaration=True)
PYREPORT
while IFS= read -r -d '' f && IFS= read -r -d '' status && IFS= read -r -d '' name &&
      IFS= read -r -d '' output && IFS= read -r -d '' reason; do
    ((RESULT_FILES++))
    case "$status" in
        pass)
            ((PASS++))
            if [[ "$VERBOSE" == "1" ]]; then
                echo "  PASS  $name"
            fi
            ;;
        fail)
            ((FAIL++))
            ERRORS="${ERRORS}  FAIL  $name"
            [[ -n "$output" ]] && ERRORS="$ERRORS ($output)"
            ERRORS="$ERRORS
"
            ;;
        xfail)
            ((KNOWN_FAILURE++))
            ;;
        xpas)
            # A known-failure that passes is a stale claim, not a green test.
            # Counted separately and always announced: swallowing it as PASS
            # is how 240 imported/native 139 tags sat green until a census
            # (docs/audit/KNOWN_FAILURE_XPAS_SIGNAL_2026-08-18.md). Same
            # lesson as vxpas below.
            ((XPAS++))
            XPAS_LIST="${XPAS_LIST}    $name
"
            echo "  XPAS  $name (known failure now passes)"
            ;;
        vxfail)
            # Tolerated because it is listed in tests/vacuous_expect_baseline.txt.
            # Counted and reported, never silently dropped: a tolerated failure
            # that does not appear in the summary is indistinguishable from a
            # test that never ran.
            ((VACUOUS_KNOWN++))
            if [[ "$VERBOSE" == "1" ]]; then
                echo "  VXFAIL  $name (vacuous-annotation baseline)"
            fi
            ;;
        vxpas)
            # Listed in the baseline but now passing. Always announced, not only
            # under --verbose: the baseline must shrink as annotations are fixed,
            # and a stale entry silently absorbing a pass is how a baseline rots
            # into a permanent mute.
            ((PASS++))
            VACUOUS_STALE="${VACUOUS_STALE}    $name
"
            ;;
        skip)
            ((SKIP++))
            if [[ "$VERBOSE" == "1" ]]; then
                echo "  SKIP  $name ($reason)"
            fi
            ;;
        *)
            # A result file whose status cannot be parsed -- truncated or
            # malformed JSON, the realistic producer being a worker killed
            # mid-write. Dropping it made the totals undercount: a failing
            # test that vanishes is a silent green (the same reasoning as the
            # vxfail comment above, applied to the parse-failure path).
            # Count it and fail below instead of silently omitting it.
            ((UNPARSED++))
            echo "  UNPARSED  $f (status=[$status])" >&2
            ;;
    esac
done < "$TEST_TMP/summary"

# Generate output
echo ""
echo "=== Results ==="
echo "  Pass: $PASS"
echo "  Fail: $FAIL"
[[ $KNOWN_FAILURE -gt 0 ]] && echo "  Known failures: $KNOWN_FAILURE"
[[ $XPAS -gt 0 ]] && echo "  Unexpected passes (stale known-failure): $XPAS"
[[ $VACUOUS_KNOWN -gt 0 ]] && echo "  Vacuous-annotation baseline (tolerated): $VACUOUS_KNOWN"
[[ $FLAKY -gt 0 ]] && echo "  Flaky: $FLAKY"
echo "  Skip: $SKIP"
echo "  Total: $((PASS + FAIL + SKIP + KNOWN_FAILURE + VACUOUS_KNOWN + XPAS))"
[[ $UNPARSED -gt 0 ]] && echo "  Unparsed: $UNPARSED"

# Completeness: the counts above must describe every filtered test exactly
# once. Three ways to lose that, each previously silent:
#   - a result file no parser branch recognizes (UNPARSED above);
#   - a filtered test whose result file never appeared (worker died first);
#   - a run that selected nothing at all (0 == 0 reading as "all tests
#     passed" -- the vacuity failure mode; in CI an empty selection means the
#     corpus or the glob broke, so it must fail, not report green).
# CI-state readers must distinguish "the instrument did not answer" from "the
# answer was an empty selected set" (docs/governance/CI_TRUST_CONTRACT.md).
if [[ $UNPARSED -gt 0 ]]; then
    echo "INCOMPLETE: $UNPARSED result file(s) had no readable status -- verdicts unknown, failing instead of dropping them" >&2
    exit 1
fi
if [[ $RESULT_FILES -ne $EXPECTED_RESULTS ]]; then
    echo "INCOMPLETE: $EXPECTED_RESULTS filtered test(s) ran but $RESULT_FILES result file(s) were found -- a worker exited before writing its result, so the totals above undercount" >&2
    exit 1
fi
if [[ $EXPECTED_RESULTS -eq 0 ]]; then
    if [[ -n "${CI:-}" ]]; then
        echo "INCOMPLETE: zero test files matched (filter=${FILTER:-none}) -- this run measured nothing; refusing to report green on an empty suite" >&2
        exit 1
    fi
    echo "WARNING: no test files matched the active filter -- this run measured nothing" >&2
fi

if [[ -n "$XPAS_LIST" ]]; then
    echo ""
    echo "=== Known-failure tags that passed in THIS run ==="
    printf '%s' "$XPAS_LIST"
    echo "  A known-failure that passes is a stale claim about this engine,"
    echo "  not a green test. Drop the tag, or add //@ requires: <engine> if"
    echo "  the claim is about a different engine than the one that just ran."
    echo "  Madaros decides a Madaros-named tag; lean_single decides whether"
    echo "  the file needs requires: madaros. Zeros on one engine do not"
    echo "  license dropping a tag about the other."
fi

if [[ -n "$VACUOUS_STALE" ]]; then
    echo ""
    echo "=== Vacuous-annotation baseline entries that passed in THIS run ==="
    printf '%s' "$VACUOUS_STALE"
    echo "  The baseline is calibrated against the CI engine (souc-stage2 /"
    echo "  lean_single, via SOUNIO_TEST_SOUC_BIN). Under a different engine most"
    echo "  entries pass, so this list is only a removal instruction when the run"
    echo "  used the CI engine. Confirm there before deleting an entry."
fi

if [[ "$FORMAT" == "junit" ]]; then
    echo ""
    echo "JUnit XML written to: $JUNIT_FILE"
fi

if [[ $FAIL -gt 0 ]]; then
    echo ""
    echo "=== Failures ==="
    echo -n "$ERRORS"
    exit 1
fi

# SOUNIO_XPAS_FATAL=1 makes a stale known-failure tag fail the job.
# Default off until the remaining seed XPASses owned by other lanes
# (gum_fo_across_call, turbofish_concrete_type_mismatch) are classified.
# The Madaros known-failure recheck sets this so compiler-only PRs cannot
# rot requires:madaros tags in silence.
if [[ $XPAS -gt 0 && "${SOUNIO_XPAS_FATAL:-}" == "1" ]]; then
    echo ""
    echo "XPAS_FATAL: $XPAS known-failure tag(s) passed on this engine"
    exit 1
fi

echo ""
if [[ $XPAS -gt 0 ]]; then
    echo "Suite finished with $XPAS stale known-failure tag(s) (not a silent pass)."
else
    echo "All tests passed!"
fi
