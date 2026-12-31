#!/usr/bin/env bash
# Every inline //@ known-failure must say HOW it fails; the set that does not
# may only shrink.
#
# A bare `//@ known-failure: REASON` makes the suite accept ANY nonzero result
# as an expected failure: a later SIGSEGV, a compiler crash, or a different
# wrong answer is counted as the old, audited failure. The only pin that
# existed (tests/known_failures/hardened_diagnostics_full_suite.txt, `path|substring`)
# is loaded solely for unfiltered JUnit runs and is matched against a
# 160-character tail snippet. Found on PR #2699 (2026-09-26): a pinned
# `outside_mask=9` literature failure was still accepted with any other mask
# or a crash under `--filter`.
#
# scripts/dev/run_sio_test_suite_v2.sh now reads two pins from the test itself
# and enforces them in every mode:
#   //@ xfail-expect: TEXT   (repeatable) TEXT must occur in the full output
#   //@ xfail-exit: N        the raw souc exit code must be N (124 = timeout)
# A mismatch is a fresh FAIL; a pass is still XPAS.
#
# This gate:
#   1. Self-tests that harness behaviour against a stub compiler (no souc
#      needed): pinned match -> xfail, wrong text / wrong exit -> fail,
#      pass -> xpas, stranded or malformed pin -> fail, unpinned -> xfail,
#      and the same verdicts under --filter.
#   2. Ratchets the unpinned inline known-failures against
#      tests/known_failures/unpinned_inline_known_failures.txt: a new unpinned
#      one fails; a listed one that is now pinned, deleted or no longer a
#      known failure also fails until the baseline is shrunk. Regenerate the
#      baseline with --write-baseline, which refuses to add lines.
#
# Scope and header rule mirror the harness: the files it enumerates, and
# annotations only in the leading run of `//@ `, `// ` and blank lines (a bare
# `//` line ends the header).
#
# Usage: known_failure_pin_gate.sh [--selftest | --write-baseline]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"
HARNESS="$ROOT_DIR/scripts/dev/run_sio_test_suite_v2.sh"
BASELINE="$ROOT_DIR/tests/known_failures/unpinned_inline_known_failures.txt"

# Leading annotation header, exactly as the harness reads it.
header_lines() {
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    if [[ ! "$line" =~ ^[[:space:]]*//@\  && ! "$line" =~ ^[[:space:]]*//\  && ! "$line" =~ ^[[:space:]]*$ ]]; then
      break
    fi
    printf '%s\n' "$line"
  done < "$1"
}

# The files run_sio_test_suite_v2.sh enumerates when given no --test-list.
suite_files() {
  shopt -s nullglob
  local f
  for f in tests/run-pass/*.sio tests/compile-fail/*.sio \
           tests/ui/type/*.sio tests/ui/effect/*.sio tests/ui/ownership/*.sio \
           tests/ui/resolve/*.sio tests/ui/pattern/*.sio \
           tests/stdlib/*/test_*.sio tests/gpu/*.sio; do
    [[ -f "$f" ]] && printf '%s\n' "$f"
  done
}

unpinned_known_failures() {
  local f h strict
  strict=$(python3 scripts/ci/engine_parity_pairs.py --suite-controls) || return 1
  while IFS= read -r f; do
    h="$(header_lines "$f")"
    grep -qE '^[[:space:]]*//@ known-failure' <<<"$h" || continue
    grep -qE '^[[:space:]]*//@ xfail-(expect|exit):' <<<"$h" && continue
    # Hash-verified NS controls have mandatory refusal and execution checks.
    grep -Fxq "$f" <<<"$strict" && continue
    printf '%s\n' "$f"
  done < <(suite_files) | LC_ALL=C sort
}

selftest() {
  local tmp
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' RETURN

  # Stub compiler: `run|check|compile FILE` prints the file's `// stub-out:`
  # lines and exits with its `// stub-rc:` (default 0).
  cat > "$tmp/souc" <<'STUB'
#!/usr/bin/env bash
if [[ "${1:-}" == info ]]; then
  printf 'raw_mode: %s\n' "${PIN_STUB_MODE:-unknown}"
  exit 0
fi
f="$2"
rc=0
while IFS= read -r l; do
  case "$l" in
    "// stub-rc: "*) rc="${l#// stub-rc: }" ;;
    "// stub-out: "*) printf '%s\n' "${l#// stub-out: }" ;;
  esac
done < "$f"
exit "$rc"
STUB
  chmod +x "$tmp/souc"

  mk() {  # mk NAME RC OUT HEADER...
    local name="$1" rc="$2" out="$3"; shift 3
    { printf '%s\n' "$@"; printf '// stub-rc: %s\n// stub-out: %s\nfn main() {}\n' "$rc" "$out"; } > "$tmp/$name.sio"
    printf '%s\n' "$tmp/$name.sio" >> "$tmp/list"
  }
  local KF='//@ known-failure: selftest'
  local RP='//@ run-pass'
  local EC='//@ expect-stdout-contains: SELFTEST_PASS'
  mkdir "$tmp/fixtures"
  printf 'row\n' > "$tmp/fixtures/row.csv"
  local gold='//@ expect-stdout-file: fixtures/row.csv'
  local refusal='//@ run-refusal: READY'
  mk pin_sidecar 0 row
  mk pin_sidecar_bad 0 rows
  printf 'row\n' > "$tmp/pin_sidecar.sio.stdout"
  cp "$tmp/pin_sidecar.sio.stdout" "$tmp/pin_sidecar_bad.sio.stdout"
  mk pin_gold 0 row "$RP" "$gold"
  mk pin_extra 0 'row ' "$RP" "$gold"
  mk pin_missing 0 row "$RP" '//@ expect-stdout-file: fixtures/missing.csv'
  mk pin_path 0 row "$RP" '//@ expect-stdout-file: fixtures/../fixtures/row.csv'
  mk pin_twice 0 row "$RP" "$gold" "$gold"
  mk pin_refusal 1 READY "$refusal"
  mk pin_compile_error 1 error "$refusal"
  mk pin_signal 139 READY "$refusal"
  mk pin_success 0 READY "$refusal"
  mk pin_conflict 1 READY "$refusal" "$RP"
  mk pin_ok        1   'SELFTEST_FAIL_HONEST outside_mask=9' "$RP" "$KF" '//@ xfail-expect: FAIL_HONEST outside_mask=9' '//@ xfail-exit: 1' "$EC"
  mk pin_text      1   'SELFTEST_FAIL_HONEST outside_mask=5' "$RP" "$KF" '//@ xfail-expect: FAIL_HONEST outside_mask=9' "$EC"
  mk pin_exit      139 'SELFTEST_FAIL_HONEST outside_mask=9' "$RP" "$KF" '//@ xfail-expect: FAIL_HONEST outside_mask=9' '//@ xfail-exit: 1' "$EC"
  mk pin_passes    0   'SELFTEST_PASS'                       "$RP" "$KF" '//@ xfail-expect: FAIL_HONEST' "$EC"
  mk pin_stranded  1   'SELFTEST_FAIL_HONEST'                "$RP" '//@ xfail-expect: FAIL_HONEST' "$EC"
  mk pin_bad_exit  1   'SELFTEST_FAIL_HONEST'                "$RP" "$KF" '//@ xfail-exit: one' "$EC"
  mk unpinned      139 'anything at all'                     "$RP" "$KF" "$EC"
  # souc exits 0 but the expect-stdout check fails: the harness verdict is 1,
  # the raw souc status is 0. xfail-exit must compare the RAW status, so the
  # :0 pin is xfail and the :1 pin is a mismatch.
  mk pin_raw0      0   'SELFTEST_FAIL_HONEST'                "$RP" "$KF" '//@ xfail-exit: 0' "$EC"
  mk pin_raw0_as1  0   'SELFTEST_FAIL_HONEST'                "$RP" "$KF" '//@ xfail-exit: 1' "$EC"
  # Text the harness writes itself ("run exited 139") is not souc output.
  mk pin_harness_text 139 'segfault-ish noise'               "$RP" "$KF" '//@ xfail-expect: run exited 139' "$EC"
  # A status outside 0-255 can never match: refused, not a silent non-pin.
  mk pin_exit_256  1   'SELFTEST_FAIL_HONEST'                "$RP" "$KF" '//@ xfail-exit: 256' "$EC"
  # The other capture sites: check-only, compile-fail, typecheck-fail.
  mk pin_check_only 1  'error[E001] SELFTEST_FAIL_HONEST'    '//@ check-only' "$KF" '//@ xfail-expect: SELFTEST_FAIL_HONEST' '//@ xfail-exit: 1'
  mk pin_compile_fail 0 'compiled when it should not'        '//@ compile-fail' '//@ error-pattern: E001' "$KF" '//@ xfail-exit: 0'
  mk pin_compile_fail_as1 0 'compiled when it should not'    '//@ compile-fail' '//@ error-pattern: E001' "$KF" '//@ xfail-exit: 1'
  mk pin_typecheck_fail 0 'typechecked when it should not'   '//@ typecheck-fail' '//@ error-pattern: E001' "$KF" '//@ xfail-exit: 0'
  mk pin_typecheck_fail_as1 0 'typechecked when it should not' '//@ typecheck-fail' '//@ error-pattern: E001' "$KF" '//@ xfail-exit: 1'

  # Verdict per test from the JUnit report, which covers every result
  # (including the early refusals the per-result copy directory never sees).
  status_of() {  # status_of JUNIT_FILE NAME
    awk -v want="$2" '
      /<testcase name="/ {
        n = $0; sub(/.*<testcase name="/, "", n); sub(/".*/, "", n)
        cur = n
        if (cur == want && $0 ~ /\/>[[:space:]]*$/) { print "pass"; found = 1; exit }
        next
      }
      cur == want && /<failure message="stale known-failure/ { print "xpas"; found = 1; exit }
      cur == want && /<failure/                              { print "fail"; found = 1; exit }
      cur == want && /<skipped message="Known failure"/      { print "xfail"; found = 1; exit }
      END { if (!found) print "missing" }
    ' "$1"
  }

  local mode junit name want got bad=0
  for mode in unfiltered filtered; do
    junit="$tmp/junit-$mode.xml"
    local args=(--test-list "$tmp/list" --format junit)
    # Any active filter is enough: the manifest pin is never loaded under one,
    # which is exactly the mode the inline pins must still hold in.
    [[ "$mode" == filtered ]] && args+=(--filter pin)
    SOUNIO_TEST_SOUC_BIN="$tmp/souc" SOUNIO_TEST_JUNIT_FILE="$junit" \
      SOUNIO_TEST_KNOWN_FAILURES_FILE=/dev/null \
      bash "$HARNESS" "${args[@]}" > "$tmp/log-$mode" 2>&1 || true
    for name in pin_sidecar:pass pin_sidecar_bad:fail pin_gold:pass pin_extra:fail pin_missing:fail pin_path:fail pin_twice:fail \
                pin_refusal:pass pin_compile_error:fail pin_signal:fail pin_success:fail pin_conflict:fail \
                pin_ok:xfail pin_text:fail pin_exit:fail pin_passes:xpas \
                pin_stranded:fail pin_bad_exit:fail unpinned:xfail \
                pin_raw0:xfail pin_raw0_as1:fail pin_harness_text:fail \
                pin_exit_256:fail pin_check_only:xfail \
                pin_compile_fail:xfail pin_compile_fail_as1:fail \
                pin_typecheck_fail:xfail pin_typecheck_fail_as1:fail; do
      want="${name#*:}"; name="${name%%:*}"
      got="$(status_of "$junit" "$name")"
      if [[ "$got" != "$want" ]]; then
        echo "selftest FAILED ($mode): $name is '$got', expected '$want'" >&2
        bad=1
      fi
    done
  done
  # pin_exit_256 fails either way; make sure it fails as a REFUSED pin, not as
  # an ordinary exit mismatch against an unmatchable value.
  for mode in unfiltered filtered; do
    if ! awk '/<testcase name="pin_exit_256"/ { on = 1; next }
              /<testcase name="/ { on = 0 }
              on && /bad xfail pin/ { hit = 1 }
              END { exit !hit }' "$tmp/junit-$mode.xml"; then
      echo "selftest FAILED ($mode): pin_exit_256 was not refused as a bad xfail pin" >&2
      bad=1
    fi
  done
  if [[ "$bad" -ne 0 ]]; then
    sed -n '1,60p' "$tmp/log-unfiltered" >&2
    return 1
  fi

  # Manifest pins (`path|substring`, hardened_diagnostics_full_suite.txt) must
  # tell one refusal from another with the same exit status. Each pair below
  # is pinned to the E001 diagnostic; the `_other` case refuses with E200 and
  # the same rc 1 and must be a fresh FAIL. The run-pass cases bury the first
  # diagnostic under 400 bytes of later output, past the 160-character tail.
  : > "$tmp/mlist"
  local filler='// stub-out: warning: later output that pushes the first diagnostic out of the tail'
  mkm() {  # mkm NAME HEADER DIAG
    { printf '%s\n' "$2"; printf '// stub-rc: 1\n// stub-out: %s\n' "$3"
      printf '%s\n' "$filler" "$filler" "$filler" "$filler" "$filler"
      printf '// stub-out: typecheck: failed\nfn main() {}\n'; } > "$tmp/$1.sio"
    printf '%s\n' "$tmp/$1.sio" >> "$tmp/mlist"
    printf '%s|error[E001]: SELFTEST_PINNED at stdlib/x.sio:7\n' "$tmp/$1.sio" >> "$tmp/manifest"
  }
  : > "$tmp/manifest"
  mkm mf_check_same  '//@ check-only' 'error[E001]: SELFTEST_PINNED at stdlib/x.sio:7 (bundle line 7)'
  mkm mf_check_other '//@ check-only' 'error[E200]: SELFTEST_OTHER at stdlib/y.sio:9 (bundle line 9)'
  mkm mf_run_same    '//@ run-pass'   'error[E001]: SELFTEST_PINNED at stdlib/x.sio:7 (bundle line 7)'
  mkm mf_run_other   '//@ run-pass'   'error[E200]: SELFTEST_OTHER at stdlib/y.sio:9 (bundle line 9)'
  # A new error that comes first, with the pinned diagnostic still inside the
  # 160-character tail, is a regression, not the known failure. And a pin that
  # ends in a line number does not match a longer number: ":7" is not ":74".
  mkm_raw() {  # mkm_raw NAME HEADER OUT-LINE...
    local n="$1" h="$2"; shift 2
    { printf '%s\n// stub-rc: 1\n' "$h"; local l; for l in "$@"; do printf '// stub-out: %s\n' "$l"; done
      printf 'fn main() {}\n'; } > "$tmp/$n.sio"
    printf '%s\n' "$tmp/$n.sio" >> "$tmp/mlist"
    printf '%s|error[E001]: SELFTEST_PINNED at stdlib/x.sio:7\n' "$tmp/$n.sio" >> "$tmp/manifest"
  }
  mkm_raw mf_run_new_first '//@ run-pass' 'error[E200]: SELFTEST_NEW at t.sio:2 (bundle line 2)' \
    'error[E001]: SELFTEST_PINNED at stdlib/x.sio:7 (bundle line 7)' 'typecheck: failed'
  mkm_raw mf_check_longer_line '//@ check-only' \
    'error[E001]: SELFTEST_PINNED at stdlib/x.sio:74 (bundle line 74)' 'typecheck: failed'
  mkm_raw mf_run_longer_line '//@ run-pass' \
    'error[E001]: SELFTEST_PINNED at stdlib/x.sio:74 (bundle line 74)' 'typecheck: failed'
  junit="$tmp/junit-manifest.xml"
  SOUNIO_TEST_SOUC_BIN="$tmp/souc" SOUNIO_TEST_JUNIT_FILE="$junit" \
    SOUNIO_TEST_KNOWN_FAILURES_FILE="$tmp/manifest" \
    bash "$HARNESS" --test-list "$tmp/mlist" --format junit > "$tmp/log-manifest" 2>&1 || true
  for name in mf_check_same:xfail mf_check_other:fail mf_run_same:xfail mf_run_other:fail \
      mf_run_new_first:fail mf_check_longer_line:fail mf_run_longer_line:fail; do
    want="${name#*:}"; name="${name%%:*}"
    got="$(status_of "$junit" "$name")"
    if [[ "$got" != "$want" ]]; then
      echo "selftest FAILED (manifest): $name is '$got', expected '$want'" >&2
      bad=1
    fi
  done
  if [[ "$bad" -ne 0 ]]; then
    sed -n '1,60p' "$tmp/log-manifest" >&2
    return 1
  fi

  # An engine-specific annotation runs the fixture on both compilers. Only
  # the named engine may turn its pinned failure into XFAIL or its pass into XPAS.
  local kf_lean='//@ known-failure-lean_single: selftest' scope
  mk scoped_bad 1 'expected refusal' "$RP" "$kf_lean" '//@ xfail-expect: expected refusal'
  mk scoped_pass 0 SELFTEST_PASS "$RP" "$kf_lean" '//@ xfail-expect: expected refusal' "$EC"
  printf '%s\n' "$tmp/scoped_bad.sio" "$tmp/scoped_pass.sio" > "$tmp/scoped-list"
  for mode in legacy modular unknown; do
    junit="$tmp/junit-scoped-$mode.xml"
    PIN_STUB_MODE="$mode" SOUNIO_TEST_SOUC_BIN="$tmp/souc" SOUNIO_TEST_JUNIT_FILE="$junit" \
      SOUNIO_TEST_KNOWN_FAILURES_FILE=/dev/null bash "$HARNESS" --test-list "$tmp/scoped-list" \
      --format junit >"$tmp/log-scoped-$mode" 2>&1 || true
    case "$mode" in
      legacy) scope="xfail xpas" ;;
      modular) scope="fail pass" ;;
      unknown) scope="fail fail" ;;
    esac
    got="$(status_of "$junit" scoped_bad) $(status_of "$junit" scoped_pass)"
    if [[ "$got" != "$scope" ]]; then
      echo "selftest FAILED ($mode scoped known failures): got '$got', expected '$scope'" >&2
      return 1
    fi
  done

  # A pinned historical header must never turn a broken NS contract into XFAIL.
  local stem=ns_indirect_call_top_trace variant expected
  printf '%s\n' "./tests/run-pass/$stem.sio" > "$tmp/ns-list"
  cat > "$tmp/ns" <<'STUB'
#!/usr/bin/env bash
if [[ "$NS_CASE" == target && "$1" != info ]]; then
  [[ "$3" == --target && "$4" == test-target ]] || exit 2
  case "$1" in
    build) set -- "$2" "$5" "$6" ;;
    --check) set -- check "$2" ;;
    *) exit 2 ;;
  esac
fi
case "$1" in
  info) echo 'raw_mode: modular' ;;
  check)
    echo 'NS_TRACE measure=3'
    echo 'NS_TRACE measure=1'
    echo 'NS_TRACE call=1'
    echo 'NS_TRACE call=-1'
    if [[ "$NS_CASE" != bad_trace ]]; then echo 'NS_TRACE call=-1'; fi ;;
  */parity_pair_*)
    printf '#!/bin/sh\necho "PASS pair ns_indirect_call_top_trace"\n' > "$3"
    if [[ "$NS_CASE" == bad_partner ]]; then echo 'exit 2' >> "$3"; fi ;;
  *)
    echo 'error[E230] in main'
    if [[ "$NS_CASE" != missing ]]; then echo 'error[E002] in main'; fi
    case "$NS_CASE" in
      accepted) exit 0 ;;
      crash) exit 139 ;;
      emitted) touch "$3" ;;
    esac
    exit 1 ;;
esac
STUB
  chmod +x "$tmp/ns"
  for variant in valid target accepted crash emitted missing bad_trace bad_partner disabled; do
    expected=fail
    [[ "$variant" != valid && "$variant" != target ]] || expected=pass
    junit="$tmp/ns-$variant.xml"
    SOUNIO_TEST_TARGET="$(if [[ "$variant" == target ]]; then echo test-target; fi)" \
      NS_CASE="$variant" SOUNIO_NS_DISABLE="$(if [[ "$variant" == disabled ]]; then echo 1; fi)" \
      SOUNIO_TEST_SOUC_BIN="$tmp/ns" SOUNIO_TEST_JUNIT_FILE="$junit" \
      bash "$HARNESS" --test-list "$tmp/ns-list" --filter "$stem" --format junit \
      >"$tmp/log-ns-$variant" 2>&1 || true
    got="$(status_of "$junit" "$stem")"
    if [[ "$got" != "$expected" ]]; then
      cat "$tmp/log-ns-$variant" "$junit" >&2
      echo "selftest FAILED (NS $variant): got $got, expected $expected" >&2
      return 1
    fi
  done

  # The ratchet's header reader must stop where the harness stops.
  printf '//@ run-pass\n//\n//@ known-failure: late\nfn main() {}\n' > "$tmp/late.sio"
  if header_lines "$tmp/late.sio" | grep -q 'known-failure'; then
    echo "selftest FAILED: header reader read past a bare // line" >&2
    return 1
  fi
  echo "known_failure_pin_gate: selftest OK (28 harness cases x 2 modes, 7 manifest-pin cases, 6 engine-scoped cases, 9 NS cases, header rule)"
}

selftest

if [[ "${1:-}" == "--selftest" || "${SELFTEST:-}" == "1" ]]; then
  exit 0
fi

current="$(unpinned_known_failures)"
if [[ "${1:-}" == "--write-baseline" ]]; then
  # Shrink-only applies to the writer too: regenerating must never be a way
  # to admit a new unpinned known failure.
  if [[ -f "$BASELINE" ]]; then
    old_baseline="$(sed '/^#/d;/^[[:space:]]*$/d' "$BASELINE" | LC_ALL=C sort)"
    added="$(LC_ALL=C comm -13 <(printf '%s\n' "$old_baseline") <(printf '%s\n' "$current") | sed '/^$/d')"
    if [[ -n "$added" ]]; then
      echo "known_failure_pin_gate: REFUSED --write-baseline: it would add unpinned known failures:" >&2
      printf '  %s\n' $added >&2
      echo "  Pin them (//@ xfail-expect / //@ xfail-exit) first; the baseline only shrinks." >&2
      exit 1
    fi
  fi
  {
    echo "# Inline //@ known-failure tests with no //@ xfail-expect / //@ xfail-exit pin."
    echo "# Shrink-only: scripts/ci/known_failure_pin_gate.sh fails on any new entry and"
    echo "# on any entry that is no longer an unpinned known failure. Pin a test, then"
    echo "# regenerate with: bash scripts/ci/known_failure_pin_gate.sh --write-baseline"
    [[ -n "$current" ]] && printf '%s\n' "$current"
  } > "$BASELINE"
  echo "known_failure_pin_gate: wrote $(grep -vc '^#' "$BASELINE" || true) entries to ${BASELINE#$ROOT_DIR/}"
  exit 0
fi

[[ -f "$BASELINE" ]] || { echo "known_failure_pin_gate: FAIL: missing ${BASELINE#$ROOT_DIR/}" >&2; exit 1; }
baseline="$(sed '/^#/d;/^[[:space:]]*$/d' "$BASELINE" | LC_ALL=C sort)"

new="$(LC_ALL=C comm -13 <(printf '%s\n' "$baseline") <(printf '%s\n' "$current") | sed '/^$/d')"
gone="$(LC_ALL=C comm -23 <(printf '%s\n' "$baseline") <(printf '%s\n' "$current") | sed '/^$/d')"
fail=0
if [[ -n "$new" ]]; then
  echo "known_failure_pin_gate: FAIL: new //@ known-failure without an xfail pin:" >&2
  printf '  %s\n' $new >&2
  echo "  Add //@ xfail-expect: <text the failure prints> and/or //@ xfail-exit: <rc>" >&2
  echo "  to the leading annotation block, so a different failure is not absorbed." >&2
  fail=1
fi
if [[ -n "$gone" ]]; then
  echo "known_failure_pin_gate: FAIL: baseline lists tests that are no longer unpinned known failures:" >&2
  printf '  %s\n' $gone >&2
  echo "  Shrink the baseline: bash scripts/ci/known_failure_pin_gate.sh --write-baseline" >&2
  fail=1
fi
[[ "$fail" -eq 0 ]] || exit 1
echo "known_failure_pin_gate: PASS ($(printf '%s\n' "$current" | sed '/^$/d' | wc -l | tr -d ' ') unpinned, none new)"
