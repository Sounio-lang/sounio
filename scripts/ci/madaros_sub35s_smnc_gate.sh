#!/usr/bin/env bash
# Regression gate for Horizon17 Madaros Sub-35s Relocatable Native Code Cache (.smnc):
#   1. Static + BSS < 0x80000000 verification
#   2. Uncached == Cold(.smdc+.smnc) == Warm#1 == Warm#2 == Restored 100% ELF SHA-256 parity
#   3. Shifted-offset 1-module body edit parity (sha256(uncached_edited) == sha256(smnc_edited))
#   4. Corrupt AND truncated .smncb fail-closed fallback (0 crash, exact uncached parity)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MADAROS="${SOUNIO_SUB35S_SMNC_MADAROS:-${SOUNIO_TURBO_V2_MADAROS:-${MADAROS_RAW_BIN:-$ROOT_DIR/bin/madaros}}}"
WORK="$(mktemp -d /tmp/sounio-smnc-gate.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

fail() {
  echo "[madaros-smnc-gate] FAIL: $*" >&2
  exit 1
}

[[ -x "$MADAROS" ]] || fail "missing executable: $MADAROS"

CODEGEN="$ROOT_DIR/self-hosted/native/codegen_x86_linux.sio"
grep -Fq 'fn smnc_version()' "$CODEGEN" || fail "missing smnc_version in $CODEGEN"
grep -Fq 'native_v2_write_elf_direct_linux' "$CODEGEN" || fail "missing native_v2_write_elf_direct_linux"
grep -Fq 'smnc_try_fast_warm_load' "$CODEGEN" || fail "missing smnc_try_fast_warm_load"
grep -Fq 'smnc_partial_replay_fn' "$CODEGEN" || fail "missing smnc_partial_replay_fn"

# Verify compiler ELF BSS stays strictly below 0x80000000
python3 - "$MADAROS" <<'PY' || fail "BSS segment exceeded 0x80000000"
import struct, sys
with open(sys.argv[1], "rb") as f:
    eh = f.read(64)
    if eh[:4] != b"\x7fELF":
        raise SystemExit(0)  # wrapper script
    e_phoff, = struct.unpack_from("<Q", eh, 32)
    e_phentsize, e_phnum = struct.unpack_from("<HH", eh, 54)
    f.seek(e_phoff)
    for _ in range(e_phnum):
        ph = f.read(e_phentsize)
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from("<IIQQQQQQ", ph, 0)
        if p_type == 1 and p_vaddr == 0x20000000:
            end = p_vaddr + p_memsz
            if end >= 0x80000000:
                raise SystemExit(f"BSS end=0x{end:x} >= 0x80000000")
PY

SRC="$WORK/src"
CACHE_DIR="$WORK/cache"
mkdir -p "$SRC" "$CACHE_DIR"

cat >"$SRC/mod_dep.sio" <<'EOF'
module mod_dep

pub fn dep_calc(x: i64) -> i64 with IO {
    print("dep_v1\n")
    x * 3 + 7
}
EOF

cat >"$SRC/mod_shift.sio" <<'EOF'
module mod_shift

use mod_dep::{dep_calc}

pub fn shift_fn(a: i64) -> i64 with IO {
    let v = dep_calc(a)
    v + 10
}

pub fn tail_anchor(z: i64) -> i64 with IO {
    print("tail_anchor_ok:")
    print_int(z)
    print("\n")
    z * 2
}
EOF

cat >"$SRC/main.sio" <<'EOF'
use mod_shift::{shift_fn, tail_anchor}

fn main() -> i32 with IO {
    let x = shift_fn(5)
    let y = tail_anchor(x)
    if y == 64 { 0 } else { 1 }
}
EOF

ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true
export SOUNIO_STDLIB_PATH="${SOUNIO_STDLIB_PATH:-$ROOT_DIR/stdlib}"
export SOUNIO_NV2_HANDLE_LOG2="${SOUNIO_NV2_HANDLE_LOG2:-28}"

# 1. Uncached baseline
"$MADAROS" compile "$SRC/main.sio" -o "$WORK/uncached.elf" >"$WORK/uncached.log" 2>&1 \
  || { cat "$WORK/uncached.log" >&2; fail "uncached compile failed"; }
chmod +x "$WORK/uncached.elf"
uncached_sha="$(sha256sum "$WORK/uncached.elf" | awk '{print $1}')"
uncached_out="$("$WORK/uncached.elf")"

# 2. Cold SMDC + SMNC populate
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_NATIVE_CODE_CACHE_TRACE=1 \
  "$MADAROS" compile "$SRC/main.sio" -o "$WORK/cold.elf" >"$WORK/cold.log" 2>&1 \
  || { cat "$WORK/cold.log" >&2; fail "cold SMNC compile failed"; }
cold_sha="$(sha256sum "$WORK/cold.elf" | awk '{print $1}')"
[[ "$cold_sha" == "$uncached_sha" ]] || { cat "$WORK/cold.log" >&2; fail "cold ELF sha256 mismatch: $cold_sha != $uncached_sha"; }
grep -Fq 'native_code_cache: mode=0' "$WORK/cold.log" || { cat "$WORK/cold.log" >&2; fail "cold missing mode=0"; }
smnc_file="$(find "$CACHE_DIR" -maxdepth 1 -name '*.smncb' | head -n 1)"
[[ -s "$smnc_file" ]] || fail "cold failed to produce .smncb bundle"
[[ "$(head -c4 "$smnc_file")" == "SMNC" ]] || fail "bad magic in $smnc_file"

# 3. Warm#1 & Warm#2 100% hit
for n in 1 2; do
  SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
  SOUNIO_NATIVE_CODE_CACHE_TRACE=1 \
    "$MADAROS" compile "$SRC/main.sio" -o "$WORK/warm$n.elf" >"$WORK/warm$n.log" 2>&1 \
    || { cat "$WORK/warm$n.log" >&2; fail "warm#$n compile failed"; }
  chmod +x "$WORK/warm$n.elf"
  w_sha="$(sha256sum "$WORK/warm$n.elf" | awk '{print $1}')"
  [[ "$w_sha" == "$uncached_sha" ]] || { cat "$WORK/warm$n.log" >&2; fail "warm#$n sha256 mismatch"; }
  grep -Fq 'native_code_cache: mode=1' "$WORK/warm$n.log" || { cat "$WORK/warm$n.log" >&2; fail "warm#$n missing mode=1"; }
  grep -Fq 'misses=0' "$WORK/warm$n.log" || { cat "$WORK/warm$n.log" >&2; fail "warm#$n had misses != 0"; }
  w_out="$("$WORK/warm$n.elf")"
  [[ "$w_out" == "$uncached_out" ]] || fail "warm#$n output mismatch"
done

# 4. Shifted-offset 1-module body edit (mod_dep changes code size -> shifts mod_shift & main!)
cat >"$SRC/mod_dep.sio" <<'EOF'
module mod_dep

pub fn dep_calc(x: i64) -> i64 with IO {
    print("dep_v2_shifted_offset_string\n")
    let t1 = x * 3
    let t2 = t1 + 7
    let t3 = t2 + 1
    t3 - 1
}
EOF

"$MADAROS" compile "$SRC/main.sio" -o "$WORK/edit_uncached.elf" >"$WORK/edit_uncached.log" 2>&1 \
  || { cat "$WORK/edit_uncached.log" >&2; fail "edited uncached compile failed"; }
edit_uncached_sha="$(sha256sum "$WORK/edit_uncached.elf" | awk '{print $1}')"

SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_NATIVE_CODE_CACHE_TRACE=1 \
  "$MADAROS" compile "$SRC/main.sio" -o "$WORK/edit_smnc.elf" >"$WORK/edit_smnc.log" 2>&1 \
  || { cat "$WORK/edit_smnc.log" >&2; fail "edited SMNC compile failed"; }
chmod +x "$WORK/edit_smnc.elf"
edit_smnc_sha="$(sha256sum "$WORK/edit_smnc.elf" | awk '{print $1}')"
[[ "$edit_smnc_sha" == "$edit_uncached_sha" ]] || { cat "$WORK/edit_smnc.log" >&2; fail "edited shifted-offset sha256 mismatch: $edit_smnc_sha != $edit_uncached_sha"; }
[[ "$edit_smnc_sha" != "$uncached_sha" ]] || fail "edited ELF unexpectedly identical to unedited ELF"
grep -Fq 'native_code_cache: mode=2' "$WORK/edit_smnc.log" || { cat "$WORK/edit_smnc.log" >&2; fail "edited build did not enter partial mode=2"; }
grep -qE 'hits=[1-9][0-9]*' "$WORK/edit_smnc.log" || { cat "$WORK/edit_smnc.log" >&2; fail "edited build had 0 partial hits"; }
"$WORK/edit_smnc.elf" | grep -Fq "dep_v2_shifted_offset_string" || fail "edited runtime output missing updated string"

# 5. Restore & verify parity back to uncached_sha
cat >"$SRC/mod_dep.sio" <<'EOF'
module mod_dep

pub fn dep_calc(x: i64) -> i64 with IO {
    print("dep_v1\n")
    x * 3 + 7
}
EOF
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_NATIVE_CODE_CACHE_TRACE=1 \
  "$MADAROS" compile "$SRC/main.sio" -o "$WORK/restored.elf" >"$WORK/restored.log" 2>&1 \
  || { cat "$WORK/restored.log" >&2; fail "restored compile failed"; }
restored_sha="$(sha256sum "$WORK/restored.elf" | awk '{print $1}')"
[[ "$restored_sha" == "$uncached_sha" ]] || fail "restored sha256 mismatch"

# 6. Corrupt byte + Truncated .smncb fail-closed fallback
smnc_file="$(find "$CACHE_DIR" -maxdepth 1 -name '*.smncb' | head -n 1)"
printf '\xff\xaa\x55\x00' | dd of="$smnc_file" bs=1 seek=256 conv=notrunc status=none
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_NATIVE_CODE_CACHE_TRACE=1 \
  "$MADAROS" compile "$SRC/main.sio" -o "$WORK/corrupt.elf" >"$WORK/corrupt.log" 2>&1 \
  || { cat "$WORK/corrupt.log" >&2; fail "corrupt .smncb fallback compile failed"; }
corrupt_sha="$(sha256sum "$WORK/corrupt.elf" | awk '{print $1}')"
[[ "$corrupt_sha" == "$uncached_sha" ]] || fail "corrupt .smncb fallback sha256 mismatch"
grep -Fq 'native_code_cache: mode=0' "$WORK/corrupt.log" || { cat "$WORK/corrupt.log" >&2; fail "corrupt .smncb did not fall back to mode=0"; }

truncate -s 512 "$smnc_file"
SOUNIO_MODULE_IR_CACHE_DIR="$CACHE_DIR" \
SOUNIO_NATIVE_CODE_CACHE_TRACE=1 \
  "$MADAROS" compile "$SRC/main.sio" -o "$WORK/trunc.elf" >"$WORK/trunc.log" 2>&1 \
  || { cat "$WORK/trunc.log" >&2; fail "truncated .smncb fallback compile failed"; }
trunc_sha="$(sha256sum "$WORK/trunc.elf" | awk '{print $1}')"
[[ "$trunc_sha" == "$uncached_sha" ]] || fail "truncated .smncb fallback sha256 mismatch"
grep -Fq 'native_code_cache: mode=0' "$WORK/trunc.log" || { cat "$WORK/trunc.log" >&2; fail "truncated .smncb did not fall back to mode=0"; }

echo "MADAROS_SUB35S_SMNC_GATE_OK sha256=$uncached_sha"
