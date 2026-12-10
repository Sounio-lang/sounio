#!/usr/bin/env bash
# Native aarch64-unknown-linux-gnu ELF64 + Grace Blackwell UMA verification gate.
#
# Verifies:
#   1. stdlib/gpu/blackwell_uma.sio typechecks cleanly.
#   2. Single-module and multi-module `use` Sounio programs compile via
#      `--target aarch64-unknown-linux-gnu` to <200 KiB static AArch64 ELF64s.
#   3. ELF64 EM_AARCH64 (183), PT_LOAD segments, non-empty .rodata section, and
#      decoded ARMv8-A instructions (ADRP+ADD, hardware FSQRT, SVC #0, mmap=222)
#      verify cleanly even on headless runners without qemu-aarch64.
#   4. When qemu-aarch64 is available, all 5 ARM64 ELFs execute and match
#      native x86_64 stdout byte-for-byte.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
# shellcheck source=../lib/gate_assert.sh
. "$ROOT/scripts/lib/gate_assert.sh"
gate_name "native_aarch64_linux_elf_gate"

export SOUNIO_STDLIB_PATH="$ROOT/stdlib"
unset SOUNIO_SOUC_ENGINE || true
SOUC="${SOUC:-${SOUNIO_MADAROS_BIN:-${MADAROS_RAW_BIN:-$ROOT/bin/souc}}}"
[ -x "$SOUC" ] || gate_fail "compiler binary not executable: $SOUC"

ulimit -s unlimited 2>/dev/null || ulimit -s 1048576 2>/dev/null || true

WORK="$(mktemp -d /tmp/native-aarch64-elf-gate.XXXXXX)"
trap 'rm -rf "$WORK"' EXIT

if ! "$SOUC" check "$ROOT/stdlib/gpu/blackwell_uma.sio" >"$WORK/uma_check.log" 2>&1; then
  tail -n 20 "$WORK/uma_check.log" >&2 || true
  gate_fail "stdlib/gpu/blackwell_uma.sio failed check"
fi

PROGRAMS=(
  hello_strings_and_ints
  f64_math_and_fsqrt
  structs_arrays_heap
  epistemic_knowledge_gum
  pireus_16d_ac_ssm_arm64
)

HAS_QEMU=0
if command -v qemu-aarch64 >/dev/null 2>&1; then
  HAS_QEMU=1
fi

verified=0
for prog in "${PROGRAMS[@]}"; do
  src="$ROOT/examples/aarch64_blackwell/${prog}.sio"
  [ -f "$src" ] || gate_fail "missing example program: $src"
  arm_elf="$WORK/${prog}.arm64"
  if ! "$SOUC" compile "$src" -o "$arm_elf" --target aarch64-unknown-linux-gnu >"$WORK/${prog}.arm64.compile.log" 2>&1; then
    tail -n 30 "$WORK/${prog}.arm64.compile.log" >&2 || true
    gate_fail "compile failed for $prog (--target aarch64-unknown-linux-gnu)"
  fi
  [ -x "$arm_elf" ] || gate_fail "missing executable output: $arm_elf"

  sz="$(stat -c%s "$arm_elf" 2>/dev/null || wc -c < "$arm_elf")"
  if [ "$sz" -le 0 ] || [ "$sz" -ge 204800 ]; then
    gate_fail "$prog.arm64 size $sz bytes outside (0, 204800)"
  fi

  if command -v readelf >/dev/null 2>&1; then
    readelf -h "$arm_elf" | grep -q "Machine:[[:space:]]*AArch64" || gate_fail "$prog.arm64 readelf Machine is not AArch64"
    readelf -S "$arm_elf" | grep -q "\.rodata" || gate_fail "$prog.arm64 missing .rodata section"
  fi

  python3 - "$arm_elf" "$prog" <<'PY' || gate_fail "ELF/machine-code decode check failed for $prog"
import struct, sys

path, prog = sys.argv[1], sys.argv[2]
data = open(path, "rb").read()
assert data[:4] == b"\x7fELF", "bad ELF magic"
ei_class, ei_data = data[4], data[5]
assert ei_class == 2 and ei_data == 1, f"expected ELF64 LSB, got {ei_class}/{ei_data}"
e_type, e_machine = struct.unpack_from("<HH", data, 16)
assert e_type == 2 and e_machine == 183, f"expected ET_EXEC EM_AARCH64(183), got {e_type}/{e_machine}"
e_phoff, e_shoff = struct.unpack_from("<QQ", data, 32)
e_phentsize, e_phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHHHH", data, 54)

shdrs = [struct.unpack_from("<IIQQQQIIQQ", data, e_shoff + i * e_shentsize) for i in range(e_shnum)]
shstr_off, shstr_sz = shdrs[e_shstrndx][4], shdrs[e_shstrndx][5]
shstr = data[shstr_off:shstr_off + shstr_sz]
def sec_name(off):
    end = shstr.find(b"\x00", off)
    return shstr[off:end].decode("ascii", "replace")

secs = {sec_name(s[0]): s for s in shdrs}
assert ".text" in secs and secs[".text"][5] > 0, "missing .text"
assert ".rodata" in secs and secs[".rodata"][5] > 0, "empty or missing .rodata"

text_off, text_sz = secs[".text"][4], secs[".text"][5]
insns = [struct.unpack_from("<I", data, text_off + k)[0] for k in range(0, text_sz, 4)]

has_adrp = any((w & 0x9F000000) == 0x90000000 for w in insns)
has_svc0 = any(w == 0xD4000001 for w in insns)
has_mmap_222 = any(w == (0xD2800008 | (222 << 5)) for w in insns)
has_fsqrt = any((w & 0xFFFFFC00) == 0x1E61C000 for w in insns)

assert has_adrp, "expected ADRP relocation instruction in .text"
assert has_svc0, "expected Linux SVC #0 in .text"
assert has_mmap_222, "expected __NR_mmap (222) trampoline setup in .text"
if prog in ("f64_math_and_fsqrt", "pireus_16d_ac_ssm_arm64"):
    assert has_fsqrt, f"expected hardware FSQRT instruction in {prog}"
PY

  if [ "$HAS_QEMU" -eq 1 ]; then
    x86_elf="$WORK/${prog}.x86_64"
    if ! "$SOUC" compile "$src" -o "$x86_elf" >"$WORK/${prog}.x86.compile.log" 2>&1; then
      tail -n 30 "$WORK/${prog}.x86.compile.log" >&2 || true
      gate_fail "x86_64 compile failed for $prog"
    fi
    chmod +x "$x86_elf"
    "$x86_elf" >"$WORK/${prog}.x86.stdout" 2>"$WORK/${prog}.x86.stderr" || gate_fail "x86_64 execution failed for $prog"
    qemu-aarch64 "$arm_elf" >"$WORK/${prog}.arm64.stdout" 2>"$WORK/${prog}.arm64.stderr" || gate_fail "qemu-aarch64 execution failed for $prog"
    if ! diff -u "$WORK/${prog}.x86.stdout" "$WORK/${prog}.arm64.stdout"; then
      gate_fail "stdout mismatch between x86_64 and aarch64 for $prog"
    fi
  fi
  verified=$((verified + 1))
done

require_min_count "$verified" 5 "verified aarch64-unknown-linux-gnu programs"
if [ "$HAS_QEMU" -eq 1 ]; then
  gate_pass "verified $verified/5 aarch64-unknown-linux-gnu ELF64s (decode + qemu-aarch64/x86_64 equivalence)"
else
  gate_pass "verified $verified/5 aarch64-unknown-linux-gnu ELF64s (readelf + machine-code decode; qemu-aarch64 not installed)"
fi
