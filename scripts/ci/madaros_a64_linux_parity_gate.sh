#!/usr/bin/env bash
# Madaros Linux aarch64 native backend parity with Linux x86-64 on real execution.
#
# CI cross-compiles many --target aarch64-linux binaries without ever executing
# them. That let Linux aarch64 silently wrap checked i64/i32/u64 + - *, unary -,
# MIN / -1 and division by zero, and segfault or corrupt memory on global array
# references passed by & / &! (header base V - header mishandled as a cell or
# payload pointer).
#
# This gate compiles every probe with Madaros for x86_64-linux and aarch64-linux,
# executes BOTH on their targets, and requires identical expected results:
#   - normal programs: exit 0, exact marker/stdout on both targets;
#   - runtime traps: exact exit status 1 (never 0, never 128+signal), expected
#     ADR-031 message, and no "NOT_TRAPPED" line.
#
# Execution backends (the gate never passes without executing aarch64):
#   - aarch64-linux runs directly when host is Linux/aarch64, otherwise via
#     SOUNIO_A64_LINUX_EXEC: executable helper taking <elf> and forwarding its
#     stdout/stderr and exact exit status (put a timeout inside the helper).
#     Helpers may execute on real ARM hardware or under qemu-aarch64 (e.g.
#     scripts/ci/exec_a64_linux_qemu.sh).
#   - x86_64-linux runs directly when host is Linux/x86_64, or via
#     SOUNIO_X86_LINUX_EXEC with the same contract. If no x86 runner exists,
#     the gate fails closed unless SOUNIO_ALLOW_NO_X86_REF=1 is explicitly set;
#     in that A64-only mode every A64 assertion (marker, exact in-range lines,
#     trap exit 1 and trap stderr line) is still enforced on the A64 target.
#
# Compiler resolution: MADAROS_RAW_BIN overrides; otherwise the canonical
# scripts/lib/resolve_madaros.sh (MADAROS_BIN).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT/stdlib}"
ulimit -s 1048576 2>/dev/null || true

RAW="${MADAROS_RAW_BIN:-}"
if [[ -z "$RAW" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/scripts/lib/resolve_madaros.sh"
  RAW="$MADAROS_BIN"
fi
[[ -x "$RAW" ]] || { echo "error: Madaros compiler not executable: $RAW" >&2; exit 2; }

RUN_X86_HELPER="${SOUNIO_X86_LINUX_EXEC:-}"
RUN_A64_HELPER="${SOUNIO_A64_LINUX_EXEC:-}"
NATIVE_X86=0
NATIVE_A64=0
[[ "$(uname -s)/$(uname -m)" == "Linux/x86_64" ]] && NATIVE_X86=1
[[ "$(uname -s)/$(uname -m)" == "Linux/aarch64" ]] && NATIVE_A64=1
HAVE_X86_REF=1
if [[ "$NATIVE_X86" -eq 0 && ( -z "$RUN_X86_HELPER" || ! -x "$RUN_X86_HELPER" ) ]]; then
  if [[ "${SOUNIO_ALLOW_NO_X86_REF:-0}" == "1" ]]; then
    HAVE_X86_REF=0
  else
    echo "error: x86_64-linux execution unavailable; run on Linux/x86_64 or set SOUNIO_X86_LINUX_EXEC to an executable helper (or explicitly set SOUNIO_ALLOW_NO_X86_REF=1 to run the A64 assertions only)" >&2
    exit 2
  fi
fi
if [[ "$NATIVE_A64" -eq 0 && ( -z "$RUN_A64_HELPER" || ! -x "$RUN_A64_HELPER" ) ]]; then
  echo "error: aarch64-linux execution unavailable; run on Linux/aarch64 or set SOUNIO_A64_LINUX_EXEC to an executable helper (refusing a cross-compile-only pass)" >&2
  exit 2
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/madaros-a64-parity.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "madaros_a64_linux_parity_gate: FAIL $*" >&2
  exit 1
}

compile_pair() { # <src> <tag>
  local src="$1" tag="$2"
  mkdir -p "$WORK/$tag"
  if [[ "$HAVE_X86_REF" -eq 1 ]]; then
    "$RAW" build "$src" --target x86_64-linux -o "$WORK/$tag/x86.elf" >"$WORK/$tag/x86.compile.log" 2>&1 ||
      { cat "$WORK/$tag/x86.compile.log" >&2; fail "$tag x86 compile failed"; }
    chmod +x "$WORK/$tag/x86.elf"
  fi
  "$RAW" build "$src" --target aarch64-linux -o "$WORK/$tag/a64.elf" >"$WORK/$tag/a64.compile.log" 2>&1 ||
    { cat "$WORK/$tag/a64.compile.log" >&2; fail "$tag aarch64 compile failed"; }
  chmod +x "$WORK/$tag/a64.elf"
}

run_one() { # <arch: x86|a64> <elf> <out> <err> -> sets RC
  local arch="$1" elf="$2" out="$3" err="$4"
  RC=0
  set +e
  if [[ "$arch" == "x86" ]]; then
    if [[ "$NATIVE_X86" -eq 1 ]]; then
      timeout 15 "$elf" >"$out" 2>"$err"
    else
      timeout 25 "$RUN_X86_HELPER" "$elf" >"$out" 2>"$err"
    fi
  else
    if [[ "$NATIVE_A64" -eq 1 ]]; then
      timeout 15 "$elf" >"$out" 2>"$err"
    else
      timeout 25 "$RUN_A64_HELPER" "$elf" >"$out" 2>"$err"
    fi
  fi
  RC=$?
  set -e
}

check_ok_marker() { # <tag> <marker>
  local tag="$1" marker="$2"
  if [[ "$HAVE_X86_REF" -eq 1 ]]; then
    run_one x86 "$WORK/$tag/x86.elf" "$WORK/$tag/x86.out" "$WORK/$tag/x86.err"
    [[ "$RC" -eq 0 ]] || fail "$tag x86 run exited $RC (expected 0): $(cat "$WORK/$tag/x86.err")"
    grep -qxF -- "$marker" "$WORK/$tag/x86.out" || fail "$tag x86 output missing '$marker': $(cat "$WORK/$tag/x86.out")"
  fi
  run_one a64 "$WORK/$tag/a64.elf" "$WORK/$tag/a64.out" "$WORK/$tag/a64.err"
  [[ "$RC" -eq 0 ]] || fail "$tag aarch64 run exited $RC (expected 0): $(cat "$WORK/$tag/a64.err")"
  grep -qxF -- "$marker" "$WORK/$tag/a64.out" || fail "$tag aarch64 output mismatch or missing '$marker': $(cat "$WORK/$tag/a64.out")"
}

if [[ "$HAVE_X86_REF" -eq 1 ]]; then
  echo "== madaros_a64_linux_parity_gate (execution on x86_64 reference and aarch64) =="
else
  echo "== madaros_a64_linux_parity_gate (aarch64 execution with pinned expected results; x86 reference skipped by explicit opt-in) =="
fi

# 1. Existing discriminating regression tests for global array references.
compile_pair "tests/run-pass/first_global_array_by_ref.sio" "first_global_ref"
check_ok_marker "first_global_ref" "FIRST_GLOBAL_ARRAY_REF_OK"

compile_pair "tests/run-pass/global_array_ref_mut.sio" "global_ref_mut"
check_ok_marker "global_ref_mut" "GLOBAL_ARRAY_REF_MUT_OK"

compile_pair "tests/run-pass/borrow_nested_excl_reborrow_loop.sio" "nested_excl_reborrow"
check_ok_marker "nested_excl_reborrow" "NESTED_EXCL_REBORROW_PASS"

# 2. Global array after >= 32 bytes of prior BSS: V - header lies at or above
# BSS_BASE, the case where the A64 backend formerly indexed V - 32 silently.
cat >"$WORK/deep_bss_ref.sio" <<'EOF'
var G0: i64 = 1
var G1: i64 = 2
var G2: i64 = 3
var G3: i64 = 4
var G4: i64 = 5
var G5: i64 = 6
var G6: i64 = 7
var G7: i64 = 8
var DEEP_ARR: [i64; 4] = [0; 4]
fn wr(a: &![i64; 4]) with Mut {
    a[0] = 1
    (*a)[1] = 2
    a[2] = 3
    (*a)[3] = 4
}
fn rd(a: &[i64; 4]) -> i64 {
    a[0] + (*a)[1] + a[2] + (*a)[3]
}
fn main() -> i32 with IO, Mut, Div, Panic {
    wr(&!DEEP_ARR)
    let s = rd(&DEEP_ARR)
    let ok = if s == 10 && G0 == 1 && G7 == 8 { true } else { false }
    if ok { println("DEEP_BSS_REF_OK") } else { print_int(s); print("\n") }
    return 0
}
EOF
compile_pair "$WORK/deep_bss_ref.sio" "deep_bss_ref"
check_ok_marker "deep_bss_ref" "DEEP_BSS_REF_OK"

# 3. In-range and wrapping arithmetic plus the i64 MIN literal still compute
# exact values (guards must not fire on valid inputs or explicit wrap builtins).
cat >"$WORK/inrange.sio" <<'EOF'
fn id(x: i64) -> i64 { x }
fn main() with IO {
  print_int(id(-9223372036854775808))
  print("\n")
  let a: i64 = id(40)
  print_int(a + 2)
  print("\n")
  let m: i64 = id(9223372036854775807)
  print_int(wrapping_add(m, 1))
  print("\n")
  print_int(wrapping_mul(m, 2))
  print("\n")
  print_int(wrapping_sub(0 - 5, 3))
  print("\n")
  let c: i32 = -100000
  print_int((c * 3) as i64)
  print("\n")
}
EOF
compile_pair "$WORK/inrange.sio" "inrange"
if [[ "$HAVE_X86_REF" -eq 1 ]]; then
  run_one x86 "$WORK/inrange/x86.elf" "$WORK/inrange/x86.out" "$WORK/inrange/x86.err"
  [[ "$RC" -eq 0 ]] || fail "inrange x86 exited $RC"
fi
run_one a64 "$WORK/inrange/a64.elf" "$WORK/inrange/a64.out" "$WORK/inrange/a64.err"
[[ "$RC" -eq 0 ]] || fail "inrange aarch64 exited $RC"
if [[ "$HAVE_X86_REF" -eq 1 ]]; then
  cmp -s "$WORK/inrange/x86.out" "$WORK/inrange/a64.out" || fail "inrange output differs: x86=$(cat "$WORK/inrange/x86.out") a64=$(cat "$WORK/inrange/a64.out")"
fi
grep -qxF -- "-9223372036854775808" "$WORK/inrange/a64.out" || fail "inrange MIN literal wrong on aarch64"
grep -qxF -- "42" "$WORK/inrange/a64.out" || fail "inrange i64 add wrong on aarch64"
grep -qxF -- "-300000" "$WORK/inrange/a64.out" || fail "inrange i32 mul wrong on aarch64"

# 4. Runtime overflow and division traps: exact exit 1 and exact ADR-031 line on
# BOTH targets. Checked arithmetic may not wrap, and a crash is not a trap.
trap_case() { # <tag> <expected-line> <decls> <expr> <printer>
  local tag="$1" msg="$2" decls="$3" expr="$4" printer="$5"
  cat >"$WORK/$tag.sio" <<EOF
var GZ: i64 = 0
var GZU: u64 = 0
fn id(x: i64) -> i64 { x }
fn id_u(x: u64) -> u64 { x }
$decls
fn main() with IO, Mut, Div, Panic {
  $printer($expr)
  print("NOT_TRAPPED\\n")
}
EOF
  compile_pair "$WORK/$tag.sio" "$tag"
  local archs=("a64")
  [[ "$HAVE_X86_REF" -eq 1 ]] && archs=("x86" "a64")
  local arch
  local family
  if [[ "$msg" == *"division by zero"* ]]; then family="sounio: division by zero"; else family="sounio: integer overflow"; fi
  for arch in "${archs[@]}"; do
    run_one "$arch" "$WORK/$tag/$arch.elf" "$WORK/$tag/$arch.out" "$WORK/$tag/$arch.err"
    [[ "$RC" -eq 1 ]] || fail "$tag $arch expected '$msg' trap exit 1, got rc=$RC (stdout=$(cat "$WORK/$tag/$arch.out") stderr=$(cat "$WORK/$tag/$arch.err"))"
    [[ ! -s "$WORK/$tag/$arch.out" ]] || fail "$tag $arch wrote stdout past the guard: $(cat "$WORK/$tag/$arch.out")"
    if [[ "$arch" == "a64" ]]; then
      grep -qF -- "$family" "$WORK/$tag/$arch.err" || fail "$tag aarch64 trap stderr missing '$family': $(cat "$WORK/$tag/$arch.err")"
      if [[ "$HAVE_X86_REF" -eq 1 ]] && grep -qF "sounio:" "$WORK/$tag/x86.err"; then
        local xline
        xline="$(grep -m1 'sounio:' "$WORK/$tag/x86.err" | sed 's/ at .*$//')"
        grep -qF -- "$xline" "$WORK/$tag/$arch.err" || fail "$tag trap kind mismatch: x86 stderr '$xline' vs aarch64 stderr '$(cat "$WORK/$tag/$arch.err")'"
      fi
    fi
  done
}

trap_case "i64_add_ovf" "sounio: integer overflow (i64 +)" "" "id(9223372036854775807) + 1" "print_int"
trap_case "i64_sub_ovf" "sounio: integer overflow (i64 -)" "" "id(0 - 9223372036854775807 - 1) - 1" "print_int"
trap_case "i64_mul_ovf" "sounio: integer overflow (i64 *)" "" "id(3037000500) * id(3037000500)" "print_int"
trap_case "i64_neg_ovf" "sounio: integer overflow (i64 unary -)" "" "-id(0 - 9223372036854775807 - 1)" "print_int"
trap_case "i32_add_ovf" "sounio: integer overflow (i32 +)" "" "(id(2147483647) as i32) + 1" "print_int"
trap_case "i32_sub_ovf" "sounio: integer overflow (i32 -)" "" "(id(0 - 2147483647 - 1) as i32) - 1" "print_int"
trap_case "i32_mul_ovf" "sounio: integer overflow (i32 *)" "" "(id(46341) as i32) * (id(46341) as i32)" "print_int"
trap_case "i64_div_zero" "sounio: division by zero (i64 /)" "" "id(42) / GZ" "print_int"
trap_case "i64_rem_zero" "sounio: division by zero (i64 %)" "" "id(42) % GZ" "print_int"
trap_case "u64_div_zero" "sounio: division by zero (u64 /)" "" "id_u(42) / GZU" "print_u64"
trap_case "u64_rem_zero" "sounio: division by zero (u64 %)" "" "id_u(42) % GZU" "print_u64"
trap_case "i64_div_min_m1" "sounio: integer overflow (i64 /)" "" "id(0 - 9223372036854775807 - 1) / id(0 - 1)" "print_int"
trap_case "i64_rem_min_m1" "sounio: integer overflow (i64 %)" "" "id(0 - 9223372036854775807 - 1) % id(0 - 1)" "print_int"
trap_case "u64_add_ovf" "sounio: integer overflow (u64 +)" "" "id_u(18446744073709551615) + id_u(1)" "print_u64"
trap_case "u64_sub_ovf" "sounio: integer overflow (u64 -)" "" "id_u(0) - id_u(1)" "print_u64"
trap_case "u64_mul_ovf" "sounio: integer overflow (u64 *)" "" "id_u(4294967296) * id_u(4294967296)" "print_u64"

echo "MADAROS_A64_LINUX_PARITY_GATE_OK"
