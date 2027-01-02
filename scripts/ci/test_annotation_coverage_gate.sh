#!/usr/bin/env bash
# Refuses a test file that the suite would silently skip.
#
# scripts/dev/run_sio_test_suite_v2.sh executes a file only if it carries one of
# the mode annotations or a valid .stdout sidecar, and skips it — reporting "no-annotation" — otherwise. A
# file sitting in tests/run-pass/ or tests/compile-fail/ with no //@ line
# therefore looks like coverage and runs nothing.
#
# Measured 2026-08-30, before this gate existed: 37 of 649 files in
# tests/compile-fail/ and 60 of 1852 in tests/run-pass/ were skipped this way,
# and NONE of the 97 declared the skip with //@ ignore or //@ known-failure.
# Waking them (#2287, #2290) surfaced eight live defects, among them a program
# with no main that the Madaros engine compiles to an ELF while lean_single
# refuses it with error[E221], and a test that prints "FAIL: let var binding"
# and exits 1 — it had been announcing its own failure unheard.
#
# The sweep is one-shot; this gate is what stops the next file from going
# dormant. //@ ignore and //@ known-failure count as passing: the point is not
# that every test must run, it is that a skip must be DECLARED rather than
# accidental.
#
# Scope deliberately mirrors the harness. run_sio_test_suite_v2.sh globs
# "$ROOT_DIR"/tests/run-pass/*.sio and .../compile-fail/*.sio — a single level,
# no recursion — so files in subdirectories (tests/run-pass/fixtures/,
# tests/run-pass/d3_openslice_len/) are imported leaves and multi-module parts
# that the suite never enumerates. Requiring annotations there would demand them
# of files that are not tests. If the harness ever starts recursing, this gate
# must follow it.
#
# Second check: an annotation the harness never reads. The harness reads only
# the header -- the leading run of `//@ ` lines, `//` comment lines and blank
# lines -- and stops at the first other line. A `//@ ` line after that point is
# dead text that reads as if it applied. Measured 2026-10-06: three run-pass
# files carried `//@ requires: madaros` and `//@ expect-stdout:` after a bare
# `//` line, which the harness then treated as the end of the header, so the
# lean_single Full Test Suite ran them ungated with no stdout assertion.
#
# Run with --selftest (or SELFTEST=1) to exercise the controls alone; they run
# automatically before the real check.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

# Kept in sync with the case arms in run_sio_test_suite_v2.sh: the five mode
# annotations that make a file execute, plus the two that declare a skip.
ANNOT_RE='^//@ ((run-pass|compile-fail|check-only|typecheck-fail|ignore|known-failure:?)([[:space:]]|$)|run-refusal: [A-Z][A-Z0-9_]+[[:space:]]*$)'

# The harness reads a bounded header, not the whole file; matching that keeps a
# stray mention deep in a fixture from counting as an annotation.
HEADER_LINES=20

scan_dir() {
  local dir="$1" fail=0 f
  shopt -s nullglob
  for f in "$dir"/*.sio; do
    # no -q: grep -q exits at the first match, head then dies of SIGPIPE while writing a long
    # header (tests/run-pass/builtin_trig_double_precision.sio: 74,970 bytes in 20 lines), and
    # under pipefail the file was reported as unannotated about 3% of the time.
    if [[ -f "$f.stdout" && -s "$f.stdout" && ! -L "$f.stdout" ]]; then
      continue
    fi
    if ! head -n "$HEADER_LINES" "$f" | grep -E "$ANNOT_RE" >/dev/null; then
      echo "$f: no //@ annotation in the first $HEADER_LINES lines." >&2
      echo "  The suite will skip this file and report it as \"no-annotation\"," >&2
      echo "  so it looks like coverage and runs nothing. Add the mode it needs" >&2
      echo "  (//@ run-pass, //@ run-refusal: MARKER, //@ compile-fail, //@ check-only, //@ typecheck-fail)" >&2
      echo "  or declare the skip (//@ ignore, //@ known-failure) with a reason." >&2
      fail=1
    fi
  done
  return "$fail"
}

# Kept in sync with the header loop in run_sio_test_suite_v2.sh: same three
# line shapes, a bare `//` included. Prints `file:line: text` per late line.
late_annotations() {
  awk '
    FNR == 1 { in_header = 1 }
    in_header && ($0 ~ /^[[:space:]]*\/\/@ / || $0 ~ /^[[:space:]]*\/\/([[:space:]]|$)/ || $0 ~ /^[[:space:]]*$/) { next }
    { in_header = 0 }
    /^[[:space:]]*\/\/@ / { print FILENAME ":" FNR ": " $0 }
  ' "$@"
}

scan_late() {
  local dir="$1" hits
  shopt -s nullglob
  local files=("$dir"/*.sio)
  [[ ${#files[@]} -gt 0 ]] || return 0
  hits="$(late_annotations "${files[@]}")"
  [[ -z "$hits" ]] && return 0
  printf '%s\n' "$hits" >&2
  echo "  The harness stops reading annotations at the first line that is not" >&2
  echo "  \`//@ \`, a \`//\` comment or blank, so the lines above are never applied." >&2
  echo "  Move them into the leading comment block." >&2
  return 1
}

selftest() {
  local tmp
  tmp="$(mktemp -d)"
  trap 'rm -rf "$tmp"' RETURN

  # 1. a file with no annotation must be refused -- the whole point
  printf 'fn main() -> i64 { 0 }\n' > "$tmp/bare.sio"
  if scan_dir "$tmp" 2>/dev/null; then
    echo "selftest FAILED: an unannotated test file was accepted" >&2
    return 1
  fi
  : > "$tmp/bare.sio.stdout"
  if scan_dir "$tmp" 2>/dev/null; then
    echo "selftest FAILED: empty stdout sidecar accepted" >&2
    return 1
  fi
  printf 'OK\n' > "$tmp/oracle"
  rm "$tmp/bare.sio.stdout"
  ln -s oracle "$tmp/bare.sio.stdout"
  if scan_dir "$tmp" 2>/dev/null; then
    echo "selftest FAILED: symlink stdout sidecar accepted" >&2
    return 1
  fi
  rm "$tmp/bare.sio.stdout"
  mv "$tmp/oracle" "$tmp/bare.sio.stdout"
  scan_dir "$tmp" || return 1
  rm -f "$tmp/bare.sio" "$tmp/bare.sio.stdout"
  printf '//@ run-refusal: invalid\n' > "$tmp/invalid.sio"
  if scan_dir "$tmp" 2>/dev/null; then
    echo "selftest FAILED: invalid refusal marker accepted" >&2
    return 1
  fi
  rm "$tmp/invalid.sio"

  # 2. an annotation buried past the header must NOT rescue the file, or the
  #    check could be satisfied by a mention the harness never reads
  { printf '// filler\n%.0s' $(seq 1 25); printf '//@ run-pass\nfn main() -> i64 { 0 }\n'; } > "$tmp/late.sio"
  if scan_dir "$tmp" 2>/dev/null; then
    echo "selftest FAILED: an annotation past the header window was accepted" >&2
    return 1
  fi
  rm -f "$tmp/late.sio"

  # 3. each accepted annotation must actually be accepted
  local a
  for a in run-pass "run-refusal: REQUIRED_MARKER" compile-fail check-only typecheck-fail ignore known-failure; do
    printf '//@ %s\nfn main() -> i64 { 0 }\n' "$a" > "$tmp/ok.sio"
    if ! scan_dir "$tmp" 2>/dev/null; then
      echo "selftest FAILED: //@ $a was refused" >&2
      return 1
    fi
    rm -f "$tmp/ok.sio"
  done

  # 4. a //@ line after code is never read by the harness and must be refused
  printf '//@ run-pass\nfn main() -> i64 { 0 }\n//@ requires: madaros\n' > "$tmp/late_ann.sio"
  if scan_late "$tmp" 2>/dev/null; then
    echo "selftest FAILED: a //@ line past the header was accepted" >&2
    return 1
  fi
  rm -f "$tmp/late_ann.sio"

  # 5. a bare `//` is a header comment line, not the end of the header -- the
  #    shape of the 2026-10-06 defect; refusing it would mean the gate and the
  #    harness disagree about where the header ends. CRLF variant included.
  printf '//@ run-pass\n// text\n//\n//@ requires: madaros\n\nfn main() -> i64 { 0 }\n' > "$tmp/bare.sio"
  printf '//@ run-pass\r\n//\r\n//@ requires: madaros\r\nfn main() -> i64 { 0 }\r\n' > "$tmp/bare_crlf.sio"
  if ! scan_late "$tmp" 2>/dev/null; then
    echo "selftest FAILED: an annotation after a bare // was refused" >&2
    return 1
  fi
  rm -f "$tmp/bare.sio" "$tmp/bare_crlf.sio"

  # 7. a long header must not turn a valid file into a refusal. Measured
  #    2026-12-03: with `head | grep -q` under pipefail, grep exits at the first
  #    match, head dies of SIGPIPE writing the rest, and a correctly annotated
  #    file was reported as unannotated (CI run 47220699454, core-b). A header
  #    far larger than a pipe buffer makes that race certain rather than rare.
  { printf '//@ run-pass\n'; for _ in $(seq 1 19); do printf '// %065536d\n' 0; done; printf 'fn main() -> i64 { 0 }\n'; } > "$tmp/long_header.sio"
  local k
  for k in 1 2 3; do
    if ! scan_dir "$tmp" 2>/dev/null; then
      echo "selftest FAILED: an annotated file with a long header was refused" >&2
      return 1
    fi
  done
  rm -f "$tmp/long_header.sio"

  # 6. null control -- an empty directory must pass, so the refusals above are
  #    attributable to the files rather than to scan_dir failing generically
  if ! scan_dir "$tmp" 2>/dev/null || ! scan_late "$tmp" 2>/dev/null; then
    echo "selftest FAILED: an empty directory was refused" >&2
    return 1
  fi

  echo "test annotation selftest passed (modes, stdout files, refusal markers and header boundaries)."
}

selftest

if [[ "${1:-}" == "--selftest" || "${SELFTEST:-}" == "1" ]]; then
  exit 0
fi

RC=0
scan_dir tests/run-pass || RC=1
scan_dir tests/compile-fail || RC=1
scan_late tests/run-pass || RC=1
scan_late tests/compile-fail || RC=1

if [[ "$RC" -ne 0 ]]; then
  exit 1
fi

python3 scripts/ci/madaros_coverage.py || exit 1
echo "test annotation coverage passed: every top-level run-pass and compile-fail file either runs or declares its skip, and every //@ line is inside the header the harness reads."
