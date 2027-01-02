#!/usr/bin/env bash
# Harness self-test for //@ expect-stdout-contains, unknown expect-* keys, the
# known-failure manifest's optional `path|substring` reason pin, and
# //@ requires: vendor-material.
#
# The control the defect requires: a garbage marker must go red. If this
# script stays green while a mutated marker still passes, the bug is back.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

HARNESS="$ROOT_DIR/scripts/dev/run_sio_test_suite_v2.sh"
HARNESS_CASE="$ROOT_DIR/scripts/dev/sio_test_case.sh"
HELLO="$ROOT_DIR/tests/run-pass/hello.sio"
REAL_ONE="$ROOT_DIR/tests/run-pass/struct_array_elem_method_dispatch.sio"

fail() { echo "TEST_SUITE_ANNOTATION_SELFTEST_FAIL: $*" >&2; exit 1; }

[[ -f "$HARNESS" ]] || fail "harness missing: $HARNESS"
[[ -f "$HARNESS_CASE" ]] || fail "test-case module missing: $HARNESS_CASE"
[[ -f "$HELLO" ]] || fail "hello fixture missing"
[[ -f "$REAL_ONE" ]] || fail "control fixture missing: $REAL_ONE"

bash -n "$HARNESS"
bash -n "$HARNESS_CASE"

# Shape check: payload extraction must stay parameter-expansion, not quoted =~.
# The previous vacuous-regex bug made every expect-stdout assertion match
# the empty string. Reintroducing that shape for -contains would reimplement it.
if grep -nE '\[\[ "\$line" =~ "//@ expect-stdout-contains:\\ ' "$HARNESS" >/dev/null; then
    fail "expect-stdout-contains extraction uses quoted =~ (vacuous-regex shape)"
fi
grep -Fq 'expect-stdout-contains: "*' "$HARNESS" \
    || fail "harness does not prefix-match //@ expect-stdout-contains:"
grep -Fq 'unknown annotation:' "$HARNESS" \
    || fail "harness does not fail closed on unknown expect-* keys"

TMP="$(mktemp -d /tmp/sounio-ann-selftest.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

run_list() {
    local list="$1"
    # Unset CI so a one-file selection is allowed. Do not load the full-suite
    # known-failure manifest (that path is junit + no filter only, but be explicit).
    SOUNIO_TEST_KNOWN_FAILURES_FILE="" \
        bash "$HARNESS" --test-list "$list" --jobs 1 --verbose
}

run_job_probe() {
    local expected="$1" log="$2"
    shift 2
    local -a env_args=() harness_args=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do
        env_args+=("$1")
        shift
    done
    if [[ "${1:-}" == "--" ]]; then
        shift
        harness_args=("$@")
    fi
    expect_rc 0 "$log" env \
        -u SOUNIO_TEST_JOBS_DYNAMIC -u SOUNIO_TEST_JOBS_CAP \
        SOUNIO_TEST_KNOWN_FAILURES_FILE="" \
        SOUNIO_TEST_CPU_COUNT=8 \
        SOUNIO_TEST_JOBS= \
        SOUNIO_TEST_SOUC_BIN="$TMP/mock-souc" \
        "${env_args[@]}" \
        CI=1 \
        bash "$HARNESS" --test-list "$TMP/list_jobs.txt" "${harness_args[@]}"
    grep -Fxq "Parallel jobs: $expected" "$log" \
        || fail "expected Parallel jobs: $expected; got $(grep -F 'Parallel jobs:' "$log" | tail -1)"
}

# Like run_list, but loads the given scratch manifest instead of disabling it --
# for the known-failure reason-pin cases below.
run_list_with_manifest() {
    local list="$1" manifest="$2"
    SOUNIO_TEST_KNOWN_FAILURES_FILE="$manifest" \
        bash "$HARNESS" --test-list "$list" --jobs 1 --verbose
}

expect_rc() {
    local want="$1"
    local log="$2"
    shift 2
    set +e
    "$@" >"$log" 2>&1
    local rc=$?
    set -e
    [[ "$rc" -eq "$want" ]] || {
        echo "----- log -----" >&2
        cat "$log" >&2
        fail "expected exit $want, got $rc"
    }
}

# --- 0. CI job scaling follows CPU and memory, remains capped and honors overrides ---
cat > "$TMP/mock-souc" <<'MOCK'
#!/usr/bin/env bash
case "$1" in
    run) echo 'Hello, Sounio!' ;;
    check) echo 'check: OK' ;;
esac
MOCK
chmod +x "$TMP/mock-souc"
printf '%s\n' "$HELLO" > "$TMP/list_jobs.txt"
run_job_probe 1 "$TMP/jobs_low_memory.log" \
    SOUNIO_TEST_CPU_COUNT=4 \
    SOUNIO_TEST_JOBS=4 \
    SOUNIO_TEST_MEMORY_BYTES=$((2 * 1024 * 1024 * 1024))
run_job_probe 4 "$TMP/jobs_low_cpu.log" \
    SOUNIO_TEST_CPU_COUNT=2 \
    SOUNIO_TEST_MEMORY_BYTES=$((8 * 1024 * 1024 * 1024))
run_job_probe 8 "$TMP/jobs_four_cpu.log" \
    SOUNIO_TEST_CPU_COUNT=4 \
    SOUNIO_TEST_JOBS=4 \
    SOUNIO_TEST_MEMORY_BYTES=$((16 * 1024 * 1024 * 1024))
run_job_probe 4 "$TMP/jobs_implicit_default.log" \
    SOUNIO_TEST_MEMORY_BYTES=$((8 * 1024 * 1024 * 1024))
run_job_probe 8 "$TMP/jobs_default_cap.log" \
    SOUNIO_TEST_CPU_COUNT=32 \
    SOUNIO_TEST_MEMORY_BYTES=$((64 * 1024 * 1024 * 1024))
run_job_probe 2 "$TMP/jobs_cap.log" \
    SOUNIO_TEST_MEMORY_BYTES=$((8 * 1024 * 1024 * 1024)) \
    SOUNIO_TEST_JOBS_CAP=2
run_job_probe 3 "$TMP/jobs_dynamic_disabled.log" \
    SOUNIO_TEST_MEMORY_BYTES=$((8 * 1024 * 1024 * 1024)) \
    SOUNIO_TEST_JOBS_DYNAMIC=0 -- --jobs 3
run_job_probe 12 "$TMP/jobs_explicit_high.log" \
    SOUNIO_TEST_MEMORY_BYTES=$((8 * 1024 * 1024 * 1024)) \
    SOUNIO_TEST_JOBS_CAP=2 -- --jobs 12

# Exercise the same raw ELF -> native wrapper route as Full Test Suite.
# The compiler logs the source path (including 77); the program prints 0.
if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    (
        export SOUNIO_TEST_SOUC_BIN="$ROOT_DIR/bin/souc-lean-single-x86_64"
        export SOUNIO_TEST_RESULTS_DIR="$TMP/native-results"
        for key in expect-stdout expect-stdout-contains; do
            src="$TMP/${key}_77.sio"
            cat > "$src" <<SIO
//@ run-pass
//@ $key: 77
fn main() -> i32 with IO {
    println("0")
    return 0
}
SIO
            printf '%s\n' "$src" > "$TMP/native.list"
            expect_rc 1 "$TMP/native.log" run_list "$TMP/native.list"
            marker="missing stdout: 77"
            if [[ "$key" == expect-stdout-contains ]]; then marker="missing stdout contains: 77"; fi
            grep -Fq "$marker" "$TMP/native.log" || fail "$key: expected harness diagnostic '$marker'"
            grep -Fq "$src" "$SOUNIO_TEST_RESULTS_DIR/result_1.log" || fail "compiler log lost"

            sed -i 's/println("0")/println("177")/' "$src"
            expect_rc 0 "$TMP/native.log" run_list "$TMP/native.list"
            grep -Fq "PASS  ${src##*/}" "$TMP/native.log" || fail "$key rejected partial output"

            sed -i 's/return 0/return 9/' "$src"
            expect_rc 1 "$TMP/native.log" run_list "$TMP/native.list"
            grep -Fq "run exited 9" "$TMP/native.log" || fail "$key masked a nonzero exit"
        done
    )
fi

# --- 1. Live contains: hello prints "Hello, Sounio!" ---
cp "$HELLO" "$TMP/hello_contains.sio"
# Insert the assertion after the existing //@ run-pass line.
awk '
    NR==1 { print; print "//@ expect-stdout-contains: Hello, Sounio!"; next }
    { print }
' "$HELLO" > "$TMP/hello_contains.sio"
printf '%s\n' "$TMP/hello_contains.sio" > "$TMP/list_pass.txt"
expect_rc 0 "$TMP/pass.log" run_list "$TMP/list_pass.txt"
grep -Fq "PASS" "$TMP/pass.log" || fail "live contains marker did not PASS"

# --- 2. Garbage marker on one of the original 11 must go red ---
awk '
    { sub(/^\/\/@ expect-stdout-contains: .*/, "//@ expect-stdout-contains: THIS_MARKER_IS_GARBAGE") }
    { print }
' "$REAL_ONE" > "$TMP/garbage.sio"
grep -Fq 'THIS_MARKER_IS_GARBAGE' "$TMP/garbage.sio" \
    || fail "failed to rewrite control fixture marker"
printf '%s\n' "$TMP/garbage.sio" > "$TMP/list_garbage.txt"
expect_rc 1 "$TMP/garbage.log" run_list "$TMP/list_garbage.txt"
grep -Fq "missing stdout contains: THIS_MARKER_IS_GARBAGE" "$TMP/garbage.log" \
    || fail "garbage marker did not fail with missing stdout contains"

# --- 3. Unknown expect-* key must fail before it can pass vacuously ---
awk '
    NR==1 { print; print "//@ expect-stdout-not-a-thing: Hello, Sounio!"; next }
    { print }
' "$HELLO" > "$TMP/unknown.sio"
printf '%s\n' "$TMP/unknown.sio" > "$TMP/list_unknown.txt"
expect_rc 1 "$TMP/unknown.log" run_list "$TMP/list_unknown.txt"
grep -Fq "unknown annotation: expect-stdout-not-a-thing" "$TMP/unknown.log" \
    || fail "unknown expect-* key was not rejected"

# --- 3b. A bare `//` must not end the header ---
# It used to: every annotation after a `//` paragraph break was silently
# dropped (madaros_uninit_struct_local.sio et al., measured 2026-10-06). A
# garbage marker placed there must now be read, and so go red.
awk '
    NR==1 { print; print "//"; print "//@ expect-stdout-contains: THIS_MARKER_IS_GARBAGE"; next }
    { print }
' "$HELLO" > "$TMP/bare_comment.sio"
printf '%s\n' "$TMP/bare_comment.sio" > "$TMP/list_bare_comment.txt"
expect_rc 1 "$TMP/bare_comment.log" run_list "$TMP/list_bare_comment.txt"
grep -Fq "missing stdout contains: THIS_MARKER_IS_GARBAGE" "$TMP/bare_comment.log" \
    || fail "annotation after a bare // was not read"

# --- 3c. Prose that mentions an annotation is not that annotation ---
# The mode/requires arms match by substring. Before they were limited to lines
# starting with `//@ `, "The engine-forcing //@ ignore is removed" in a header
# comment silently ignored ffi_system_exec.sio. The fixture must still PASS.
awk '
    NR==1 { print; print "// The engine-forcing //@ ignore is removed; no `//@ requires: gpu` either."; next }
    { print }
' "$HELLO" > "$TMP/prose_mention.sio"
printf '%s\n' "$TMP/prose_mention.sio" > "$TMP/list_prose_mention.txt"
expect_rc 0 "$TMP/prose_mention.log" run_list "$TMP/list_prose_mention.txt"
grep -Fq "PASS  prose_mention.sio" "$TMP/prose_mention.log" \
    || fail "an annotation mentioned in header prose was applied"

# --- 4/5/6. Known-failure manifest reason pin (path|substring) ---
# A deterministic, non-timing-dependent failure: fixed exit code, fixed marker.
# Never listed under tests/, so the ordinary suite (which globs tests/run-pass/*.sio
# etc.) never sees it; only --test-list here does.
cat > "$TMP/reason_fixture.sio" <<'SIO'
//@ run-pass
fn main() -> i32 with IO {
    println("selftest_reason_marker_9f3c1")
    1
}
SIO
printf '%s\n' "$TMP/reason_fixture.sio" > "$TMP/list_reason.txt"

# 4. Matching reason: the pin's substring is in test_output ("run exited 1 | ...
#    selftest_reason_marker_9f3c1") -> laundered as a known failure, exit 0.
printf '%s|selftest_reason_marker_9f3c1\n' "$TMP/reason_fixture.sio" > "$TMP/manifest_match.txt"
expect_rc 0 "$TMP/reason_match.log" run_list_with_manifest "$TMP/list_reason.txt" "$TMP/manifest_match.txt"
grep -Fq "Known failures: 1" "$TMP/reason_match.log" \
    || fail "matching reason pin was not accepted as a known failure"

# 5. Mismatching reason: the pin's substring is not in test_output -> a fresh FAIL,
#    not a repeat of whatever the entry was audited for. This is the case the
#    plain-path form (no |) cannot catch: it would launder ANY failure.
printf '%s|THIS_SUBSTRING_IS_NOT_IN_THE_OUTPUT\n' "$TMP/reason_fixture.sio" > "$TMP/manifest_mismatch.txt"
expect_rc 1 "$TMP/reason_mismatch.log" run_list_with_manifest "$TMP/list_reason.txt" "$TMP/manifest_mismatch.txt"
grep -Fq "known-failure reason mismatch" "$TMP/reason_mismatch.log" \
    || fail "mismatching reason pin did not report a reason mismatch"
grep -Fq "FAIL  reason_fixture.sio" "$TMP/reason_mismatch.log" \
    || fail "mismatching reason pin did not fail the suite"

# 6. Legacy plain-path entry (no |): unaffected by the reason-pin feature, still
#    laundered whatever the failure is, exactly as before this feature existed.
printf '%s\n' "$TMP/reason_fixture.sio" > "$TMP/manifest_legacy.txt"
expect_rc 0 "$TMP/reason_legacy.log" run_list_with_manifest "$TMP/list_reason.txt" "$TMP/manifest_legacy.txt"
grep -Fq "Known failures: 1" "$TMP/reason_legacy.log" \
    || fail "legacy plain-path entry regressed"

# --- 7/8/9. //@ requires: vendor-material (#2820) ---
# The material a test reads is named in its .args sidecar. Absent material is a
# SKIP that names the missing path (not a known failure); present material lets
# the test run; a missing sidecar is a test-authoring error (FAIL).
awk '
    NR==1 { print; print "//@ requires: vendor-material"; next }
    { print }
' "$HELLO" > "$TMP/vendor_missing.sio"
printf '%s\n' "$TMP/no_such_vendor_file_7b2e.pdf" > "$TMP/vendor_missing.sio.args"
printf '%s\n' "$TMP/vendor_missing.sio" > "$TMP/list_vendor_missing.txt"
expect_rc 0 "$TMP/vendor_missing.log" run_list "$TMP/list_vendor_missing.txt"
grep -Fq "SKIP  vendor_missing.sio (requires:vendor-material (missing $TMP/no_such_vendor_file_7b2e.pdf))" "$TMP/vendor_missing.log" \
    || fail "vendor-material test with absent material was not skipped naming the path"

cp "$TMP/vendor_missing.sio" "$TMP/vendor_present.sio"
printf '%s\n' "$HELLO" > "$TMP/vendor_present.sio.args"
printf '%s\n' "$TMP/vendor_present.sio" > "$TMP/list_vendor_present.txt"
expect_rc 0 "$TMP/vendor_present.log" run_list "$TMP/list_vendor_present.txt"
grep -Fq "PASS  vendor_present.sio" "$TMP/vendor_present.log" \
    || fail "vendor-material test with its material present did not run"

cp "$TMP/vendor_missing.sio" "$TMP/vendor_nosidecar.sio"
printf '%s\n' "$TMP/vendor_nosidecar.sio" > "$TMP/list_vendor_nosidecar.txt"
expect_rc 1 "$TMP/vendor_nosidecar.log" run_list "$TMP/list_vendor_nosidecar.txt"
grep -Fq "requires: vendor-material but no .args sidecar" "$TMP/vendor_nosidecar.log" \
    || fail "vendor-material test without a sidecar did not fail"

# --- 10. CI job scaling is bounded and reversible ---
run_job_probe 2 "$TMP/ci-capped.log" \
    SOUNIO_TEST_JOBS_DYNAMIC=1 SOUNIO_TEST_CPU_COUNT=4 \
    SOUNIO_TEST_MEMORY_BYTES=8589934592 SOUNIO_TEST_JOBS_CAP=2 -- --jobs 1
run_job_probe 1 "$TMP/ci-fixed.log" \
    SOUNIO_TEST_JOBS_DYNAMIC=0 -- --jobs 1
# An implicit host-CPU default must still obey the memory bound.
run_job_probe 4 "$TMP/ci-implicit.log" \
    SOUNIO_TEST_JOBS_DYNAMIC=1 SOUNIO_TEST_CPU_COUNT=16 \
    SOUNIO_TEST_MEMORY_BYTES=8589934592 SOUNIO_TEST_JOBS_CAP=8

# The same inventory must run the common case and exactly the matching witness.
if [[ "$(uname -sm)" == "Linux x86_64" ]]; then
    (
        unset SOUC_BIN SOUNIO_TEST_SOUC_BIN SOUNIO_SOUC_ENGINE SOUNIO_SOUC_BIN
        unset SOUNIO_MADAROS_AVAILABLE SOUNIO_SOUC_RAW_MODE MADAROS_RAW_BIN SOUNIO_MADAROS_BIN
        seed="$ROOT_DIR/bin/souc-lean-single-x86_64"
        modular="$ROOT_DIR/bin/madaros-linux-x86_64"
        madaros_case=a1_3_release_r1_self_cancel.sio
        seed_case=lean_single_compound_assign_rejected.sio
        printf '%s\n' "tests/run-pass/$madaros_case" "tests/compile-fail/$seed_case" \
            tests/run-pass/hello.sio > "$TMP/family.list"
        log="$TMP/family.log"
        family_run() {
            env "$@" bash "$HARNESS" --test-list "$TMP/family.list" --jobs 2 --verbose
        }
        check_family() {
            local run="$1" skip="$2" reason="$3"
            shift 3
            expect_rc 0 "$log" family_run "$@"
            grep -Fq "PASS  $run" "$log" || fail "missing $run"
            grep -Fq "PASS  hello.sio" "$log" || fail "missing common case"
            grep -Fq "SKIP  $skip (requires:$reason)" "$log" || fail "wrong skip for $skip"
        }
        check_madaros() { check_family "$madaros_case" "$seed_case" lean_single "$@"; }
        check_seed() { check_family "$seed_case" "$madaros_case" madaros "$@"; }

        check_madaros
        check_madaros SOUNIO_TEST_SOUC_BIN="$ROOT_DIR/bin/madaros"
        check_madaros SOUNIO_TEST_SOUC_BIN="$ROOT_DIR/bin/souc" SOUNIO_SOUC_BIN="$seed"
        check_seed SOUNIO_TEST_SOUC_BIN="$ROOT_DIR/bin/souc" SOUNIO_SOUC_ENGINE=lean_single
        check_madaros SOUNIO_TEST_SOUC_BIN="$modular"
        check_madaros SOUNIO_TEST_SOUC_BIN="$modular" SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_SOUC_RAW_MODE=modular
        check_seed SOUNIO_SOUC_ENGINE=lean_single MADAROS_RAW_BIN="$modular"
        check_seed SOUNIO_TEST_SOUC_BIN="$seed" SOUNIO_TEST_JOBS_DYNAMIC=0 CI=true
        ln -s "$seed" "$TMP/madaros-misnamed"
        check_seed SOUNIO_TEST_SOUC_BIN="$TMP/madaros-misnamed"
        check_seed SOUNIO_TEST_SOUC_BIN="$ROOT_DIR/scripts/ci/souc-native-wrapper.sh" SOUNIO_TEST_NATIVE_BIN="$seed"
        expect_rc 1 "$log" family_run SOUNIO_TEST_SOUC_BIN="$TMP/mock-souc"
        for family in lean_single madaros; do
            grep -Fq "cannot identify compiler for requires:$family" "$log" || fail "opaque wrapper: $family"
        done
        grep -Fq 'PASS  hello.sio' "$log" || fail "opaque wrapper lost common case"
        for flag in 0 1 invalid; do
            expect_rc 2 "$log" family_run SOUNIO_TEST_SOUC_BIN="$seed" SOUNIO_MADAROS_AVAILABLE="$flag"
            grep -Fq 'SOUNIO_MADAROS_AVAILABLE' "$log" || fail "missing flag diagnostic"
            ! grep -q '^Found ' "$log" || fail "started workers for inconsistent family"
        done
        expect_rc 2 "$log" family_run SOUNIO_TEST_SOUC_BIN=/bin/true
        grep -Fq 'cannot identify compiler' "$log" || fail "accepted unknown ELF"
        expect_rc 2 "$log" family_run SOUNIO_TEST_SOUC_BIN="$seed" SOUNIO_SOUC_RAW_MODE=modular
        grep -Fq 'SOUNIO_SOUC_RAW_MODE' "$log" || fail "accepted conflicting raw mode"
    )
fi

echo "TEST_SUITE_ANNOTATION_SELFTEST_PASS"
