#!/usr/bin/env bash
# Pireus material tests that need argv are RUN, with their argv.
#
# Sidecars name one input per line. Exercise the compiled ELF directly with
# and without argv. Set PIREUS_VENDOR_DIR to a directory containing intel.pdf
# and xed.txt for a mandatory, hash-checked replay without global /tmp files.
#
# Selection is by sidecar, not by a list in this script: every
# test_pireus_*.sio with a .args file is run unless its header declares
# //@ known-failure, or declares //@ requires: vendor-material and a path its
# sidecar names (vendor material the repository cannot carry) is absent -- that
# skip names the missing path (#2820). Otherwise a sidecar naming a file that
# does not exist is a failure, not a skip.
#
# Positive control first: the same ELF run with NO arguments must fail. If it
# passes, the test does not read its argv and this gate would measure nothing.
set -uo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR" || exit 9
. "$ROOT_DIR/scripts/lib/gate_assert.sh"
gate_name "pireus_argv_tests"

SOUC="${SOUC:-./bin/souc}"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
RUN_TIMEOUT="${PIREUS_ARGV_RUN_TIMEOUT:-300}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

selected=0; passed=0; failed=0
for args in tests/stdlib/hardware/test_pireus_*.sio.args; do
  [[ -e "$args" ]] || continue
  src="${args%.args}"
  tag="$(basename "$src" .sio)"
  require_file "$src"
  if head -n 20 "$src" | grep -qE '^//@ *known-failure'; then
    printf 'PIREUS_ARGV_SKIP %s (declares //@ known-failure)\n' "$tag"
    continue
  fi
  vendor=false
  if head -n 20 "$src" | grep -qE '^//@ *requires: *vendor-material'; then
    vendor=true
  fi
  argv=()
  while IFS= read -r a || [[ -n "$a" ]]; do
    [[ -z "$a" ]] && continue
    digest=""
    case "$a" in
      /tmp/intel-sdm-vol-2c-326018-092.pdf)
        digest=939c9543ff98eefb80f5c5a517bf6f08e864497ea8e032334849f3e39a7b3b07
        [[ -z "${PIREUS_VENDOR_DIR:-}" ]] || a="$PIREUS_VENDOR_DIR/intel.pdf" ;;
      /tmp/pireus-xed-v2026.08.23-20260827/datafiles/avx512f/avx512-foundation-isa.xed.txt)
        digest=e9bc0522be4c1a3a3d938eab334c47e306fe759cccf376b9dfb2b9cf7aee0038
        [[ -z "${PIREUS_VENDOR_DIR:-}" ]] || a="$PIREUS_VENDOR_DIR/xed.txt" ;;
    esac
    if [[ ! -f "$a" ]]; then
      if $vendor && [[ -n "$digest" && -z "${PIREUS_VENDOR_DIR:-}" ]]; then
        printf 'PIREUS_ARGV_SKIP %s (requires: vendor-material, not in the repo: %s)\n' "$tag" "$a"
        continue 2
      fi
      printf 'PIREUS_ARGV_FAIL %s: sidecar names a missing file: %s\n' "$tag" "$a" >&2
      failed=$((failed + 1)); continue 2
    fi
    if [[ -n "$digest" ]] && ! printf '%s  %s\n' "$digest" "$a" | sha256sum -c -; then
      failed=$((failed + 1)); continue 2
    fi
    argv+=("$a")
  done < "$args"
  selected=$((selected + 1))
  elf="$work/$tag.elf"
  if ! timeout "$RUN_TIMEOUT" "$SOUC" compile "$src" -o "$elf" >"$work/$tag.compile.log" 2>&1 || [[ ! -s "$elf" ]]; then
    printf 'PIREUS_ARGV_FAIL %s: did not compile\n' "$tag" >&2
    tail -20 "$work/$tag.compile.log" >&2
    failed=$((failed + 1)); continue
  fi
  chmod +x "$elf"
  if timeout "$RUN_TIMEOUT" "$elf" >"$work/$tag.noargs.log" 2>&1; then
    printf 'PIREUS_ARGV_FAIL %s: CONTROL passed with no arguments -- it does not read its argv\n' "$tag" >&2
    failed=$((failed + 1)); continue
  fi
  rc=0
  timeout "$RUN_TIMEOUT" "$elf" "${argv[@]}" >"$work/$tag.run.log" 2>&1 || rc=$?
  if [[ "$rc" -ne 0 ]]; then
    printf 'PIREUS_ARGV_FAIL %s: rc=%s with %s argument(s)\n' "$tag" "$rc" "${#argv[@]}" >&2
    tail -20 "$work/$tag.run.log" >&2
    failed=$((failed + 1)); continue
  fi
  printf 'PIREUS_ARGV_PASS %s args=%s\n' "$tag" "${#argv[@]}"
  passed=$((passed + 1))
done

# Non-vacuity: #2821 brought six such tests. A glob that matches nothing
# reports zero failures and is not a pass.
require_min_count "$selected" 6 "argv-driven Pireus tests selected"
if [[ -n "${PIREUS_VENDOR_DIR:-}" ]]; then
  require_min_count "$passed" 11 "including all four material tests"
fi
if [[ "$failed" -ne 0 ]]; then
  gate_fail "$failed of $selected argv-driven Pireus test(s) failed"
fi
gate_pass "$passed of $selected argv-driven Pireus tests ran with their sidecar arguments and returned 0"
