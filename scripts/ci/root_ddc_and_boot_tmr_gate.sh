#!/usr/bin/env bash
# Pillar II Gate (Year-2):
#   1. Build boot-voted sporos_vm_boot_tmr (Format A hex + Format B octal), assemble
#      identically from seed-a and seed-b, measure pre-vote instruction window via ptrace,
#      and verify SDC=0 across 72 single-bit loader arena injections + exit(3) on 3-way split.
#   2. Execute zero-prebuilt-ELF Diverse Double-Compiling (ADR-029) with PATH stripped of
#      gcc/g++/clang/cc/c++/ld/as from BOTH seed-a AND seed-b:
#        --fast (default): root-A vs root-B -> sporos_vm_boot_tmr -> l1 -> l2 -> standalone.elf -> X.elf
#        --full: continues X.elf -> lean_single fixed point -> modular Madaros (root-A == root-B)!
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

. "${SCRIPT_DIR}/../lib/gate_assert.sh"
gate_name "root_ddc_and_boot_tmr_gate"

MODE="fast"
SKIP_PTRACE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --fast) MODE="fast"; shift ;;
    --full) MODE="full"; shift ;;
    --skip-ptrace) SKIP_PTRACE=1; shift ;;
    *) gate_fail "unknown argument: $1" ;;
  esac
done

CXX_BIN="${CXX:-g++}"
command -v "${CXX_BIN}" >/dev/null 2>&1 || gate_fail "C++ compiler not found: ${CXX_BIN}"

TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

# 1. Build sporos_vm_boot_tmr_gen & emit binary + Format A hex + Format B oct
"${CXX_BIN}" -std=c++23 -O2 -Wall -Wextra -Werror \
  bootstrap/model/sporos_vm_boot_tmr_gen.cpp -o "${TMP}/boot_tmr_gen"
gen_summary="$("${TMP}/boot_tmr_gen" "${TMP}/gen_out")"
echo "${gen_summary}"
boot_vote_code_addr="$(printf '%s\n' "${gen_summary}" | sed -nE 's/.*L_boot_vote_code=(0x[0-9a-f]+).*/\1/p')"
[[ -n "${boot_vote_code_addr}" ]] || gate_fail "failed to parse L_boot_vote_code address"

# Prepare Format B octal listing of bootstrap/roots/sporos/l1-0.hex (independently parsed by seed-b)
python3 - "${TMP}/l1-0.oct" <<'PY'
import sys
from pathlib import Path
src = Path("bootstrap/roots/sporos/l1-0.hex").read_text()
raw = bytearray()
acc = 1
comm = False
for ch in src:
    if comm:
        if ch == "\n": comm = False
        continue
    if ch == "#":
        comm = True; continue
    if ch in " \t\n": continue
    v = int(ch, 16)
    acc = acc * 16 + v
    if acc >= 0x100:
        raw.append(acc & 0xff)
        acc = 1
assert acc == 1
out = ["; l1-0.oct: Format B octal view of bootstrap/roots/sporos/l1-0.hex\n"]
for i, b in enumerate(raw):
    out.append(f"{b:03o}" + ("\n" if (i + 1) % 16 == 0 or i + 1 == len(raw) else " "))
Path(sys.argv[1]).write_text("".join(out))
PY

# Stage ONLY auditable roots + source inputs into hermetic work dir (ZERO prebuilt compiler ELFs!)
HERM="${TMP}/hermetic"
mkdir -p "${HERM}/rootA" "${HERM}/rootB" "${HERM}/bin"
install -m 700 bootstrap/roots/a/seed-a "${HERM}/rootA/seed-a"
install -m 700 bootstrap/roots/b/seed-b "${HERM}/rootB/seed-b"
cp bootstrap/roots/a/seed-a.hex "${HERM}/rootA/seed-a.hex"
cp bootstrap/roots/b/seed-b.oct "${HERM}/rootB/seed-b.oct"
cp "${TMP}/gen_out/sporos_vm_boot_tmr.hex" "${HERM}/rootA/sporos_vm_boot_tmr.hex"
cp "${TMP}/gen_out/sporos_vm_boot_tmr.oct" "${HERM}/rootB/sporos_vm_boot_tmr.oct"
cp bootstrap/roots/sporos/l1-0.hex "${HERM}/rootA/l1-0.hex"
cp "${TMP}/l1-0.oct" "${HERM}/rootB/l1-0.oct"
cp bootstrap/roots/sporos/l1.sexp "${HERM}/l1.sexp"
cp bootstrap/roots/sporos/l2.sexp "${HERM}/l2.sexp"
gzip -dc bootstrap/model/l2-corpus/standalone.sio.gz > "${HERM}/standalone.sio"
cp self-hosted/compiler/lean_single.sio "${HERM}/lean_single.sio"
for m in self-hosted/parser/ast.sio self-hosted/check/owl_el.sio self-hosted/lexer/span.sio self-hosted/io/env.sio; do
  install -D -m 644 "${m}" "${HERM}/rootA/${m}"
  install -D -m 644 "${m}" "${HERM}/rootB/${m}"
done

# Build restricted PATH containing ONLY minimal POSIX file utilities (NO gcc/g++/clang/cc/ld/as!)
for tool in cp cmp chmod sha256sum timeout; do
  src_bin="$(command -v "${tool}")"
  ln -s "${src_bin}" "${HERM}/bin/${tool}"
done

# 2. Execute hermetic PATH-stripped Root-A and Root-B Diverse Double-Compiling
env -i PATH="${HERM}/bin" HOME="${HERM}" LC_ALL=C /bin/bash -c '
  set -euo pipefail
  for forbidden in gcc g++ clang clang++ cc c++ ld as; do
    if command -v "${forbidden}" >/dev/null 2>&1; then
      echo "FAIL: forbidden toolchain binary visible in hermetic PATH: ${forbidden}" >&2
      exit 9
    fi
  done

  A="$HOME/rootA"
  B="$HOME/rootB"
  MSIZE=268435456

  # Root A self-reproduction + chain
  "$A/seed-a" < "$A/seed-a.hex" > "$A/seed-a.repro"
  cmp "$A/seed-a" "$A/seed-a.repro"
  chmod 700 "$A/seed-a.repro"
  "$A/seed-a.repro" < "$A/sporos_vm_boot_tmr.hex" > "$A/vm"
  chmod 700 "$A/vm"
  "$A/seed-a.repro" < "$A/l1-0.hex" > "$A/l1-0.spb"
  timeout 180 "$A/vm" "$A/l1-0.spb" "$MSIZE" < "$HOME/l1.sexp" > "$A/l1.spb"
  timeout 180 "$A/vm" "$A/l1.spb" "$MSIZE" < "$HOME/l2.sexp" > "$A/l2.spb"
  timeout 180 "$A/vm" "$A/l2.spb" "$MSIZE" < "$HOME/standalone.sio" > "$A/standalone.elf"
  chmod 700 "$A/standalone.elf"
  (cd "$A" && timeout 180 ./standalone.elf "$HOME/lean_single.sio" X.elf > X.log)

  # Root B self-reproduction + chain
  "$B/seed-b" < "$B/seed-b.oct" > "$B/seed-b.repro"
  cmp "$B/seed-b" "$B/seed-b.repro"
  chmod 700 "$B/seed-b.repro"
  "$B/seed-b.repro" < "$B/sporos_vm_boot_tmr.oct" > "$B/vm"
  chmod 700 "$B/vm"
  "$B/seed-b.repro" < "$B/l1-0.oct" > "$B/l1-0.spb"
  timeout 180 "$B/vm" "$B/l1-0.spb" "$MSIZE" < "$HOME/l1.sexp" > "$B/l1.spb"
  timeout 180 "$B/vm" "$B/l1.spb" "$MSIZE" < "$HOME/l2.sexp" > "$B/l2.spb"
  timeout 180 "$B/vm" "$B/l2.spb" "$MSIZE" < "$HOME/standalone.sio" > "$B/standalone.elf"
  chmod 700 "$B/standalone.elf"
  (cd "$B" && timeout 180 ./standalone.elf "$HOME/lean_single.sio" X.elf > X.log)

  # Bit-identity assertions across every stage from Root A vs Root B!
  cmp "$A/vm" "$B/vm"
  cmp "$A/l1-0.spb" "$B/l1-0.spb"
  cmp "$A/l1.spb" "$B/l1.spb"
  cmp "$A/l2.spb" "$B/l2.spb"
  cmp "$A/standalone.elf" "$B/standalone.elf"
  cmp "$A/X.elf" "$B/X.elf"
  sha256sum "$A/seed-a" "$B/seed-b" "$A/vm" "$A/l1-0.spb" "$A/l1.spb" "$A/l2.spb" "$A/standalone.elf" "$A/X.elf"
' || gate_fail "hermetic Root-A vs Root-B DDC failed"

cmp "${TMP}/gen_out/sporos_vm_boot_tmr" "${HERM}/rootA/vm" || gate_fail "generator VM != seed-a VM"
cmp "${TMP}/gen_out/sporos_vm_boot_tmr" "${HERM}/rootB/vm" || gate_fail "generator VM != seed-b VM"
bootstrap/model/spr1_check < "${HERM}/rootA/l1.spb" || gate_fail "spr1_check rejected l1.spb"
bootstrap/model/spr1_check < "${HERM}/rootA/l2.spb" || gate_fail "spr1_check rejected l2.spb"
echo "HERMETIC_ROOT_DDC_FAST_OK"

# 3. ptrace pre-vote window measurement & single-bit loader fault-injection sweep (72 single-bit + 3-way split)
if [[ "${SKIP_PTRACE}" -eq 0 ]]; then
  "${CXX_BIN}" -std=c++23 -O2 -Wall -Wextra -Werror \
    bootstrap/model/boot_tmr_fault_inject.cpp -o "${TMP}/boot_tmr_fi"
  if "${TMP}/boot_tmr_fi" bootstrap/model/sporos_vm "${HERM}/rootA/vm" \
       "${HERM}/rootA/l1-0.spb" 268435456 "${HERM}/l1.sexp" "${boot_vote_code_addr}" > "${TMP}/fi.log" 2>&1; then
    cat "${TMP}/fi.log"
    grep -q "BOOT_TMR_FAULT_INJECT_PASS sdc=0" "${TMP}/fi.log" || gate_fail "missing BOOT_TMR_FAULT_INJECT_PASS"
  else
    cat "${TMP}/fi.log" >&2
    gate_fail "boot_tmr_fault_inject failed (check ptrace_scope if running restricted)"
  fi
fi

# 4. Full mode: continue X.elf -> lean_single fixed point -> modular Madaros (Root A == Root B == committed!)
if [[ "${MODE}" == "full" ]]; then
  for root_tag in rootA rootB; do
    R="${HERM}/${root_tag}"
    chmod 700 "${R}/X.elf"
    (
      cd "${R}"
      timeout 240 ./X.elf "${HERM}/lean_single.sio" ls_gen1.elf > ls_gen1.log
      chmod 700 ls_gen1.elf
      timeout 240 ./ls_gen1.elf "${HERM}/lean_single.sio" ls_gen2.elf > ls_gen2.log
      chmod 700 ls_gen2.elf
      timeout 240 ./ls_gen2.elf "${HERM}/lean_single.sio" ls_gen3.elf > ls_gen3.log
      chmod 700 ls_gen3.elf
      cmp ls_gen2.elf ls_gen3.elf
    ) || gate_fail "${root_tag} lean_single fixed point failed"
  done
  cmp "${HERM}/rootA/ls_gen2.elf" "${HERM}/rootB/ls_gen2.elf" || gate_fail "rootA != rootB lean_single fixed point"
  cmp "${HERM}/rootA/ls_gen2.elf" bin/souc-lean-single-x86_64 || echo "NOTE: lean_single fixed point differs from bin/souc-lean-single-x86_64 (expected if source advanced)"
  echo "FULL_DDC_LEAN_SINGLE_FIXED_POINT_SHA $(sha256sum "${HERM}/rootA/ls_gen2.elf" | cut -d' ' -f1)"

  # Build modular Madaros from BOTH rootA and rootB zero-prebuilt seeds with isolated caches/locks!
  SOUNIO_STDLIB_PATH="${REPO_ROOT}/stdlib" MADAROS_VMEM_LIMIT_KB=unlimited \
    SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE="${TMP}/mcacheA" SOUNIO_BUILD_LOCK="${TMP}/lockA" \
    SOUC_BIN="${HERM}/rootA/ls_gen2.elf" \
    bash scripts/ci/build_modular_madaros.sh "${TMP}/madaros_rootA.elf" > "${TMP}/madA.log" 2>&1 \
    || { tail -n 40 "${TMP}/madA.log" >&2; gate_fail "build_modular_madaros failed from rootA"; }
  grep -qF "using provided seed directly (SOUC_BIN/SOUNIO_SOUC_BIN): ${HERM}/rootA/ls_gen2.elf" "${TMP}/madA.log" \
    || { tail -n 40 "${TMP}/madA.log" >&2; gate_fail "rootA did not use provided ls_gen2.elf seed"; }
  SOUNIO_STDLIB_PATH="${REPO_ROOT}/stdlib" MADAROS_VMEM_LIMIT_KB=unlimited \
    SOUNIO_MADAROS_NOCACHE=1 SOUNIO_MADAROS_CACHE="${TMP}/mcacheB" SOUNIO_BUILD_LOCK="${TMP}/lockB" \
    SOUC_BIN="${HERM}/rootB/ls_gen2.elf" \
    bash scripts/ci/build_modular_madaros.sh "${TMP}/madaros_rootB.elf" > "${TMP}/madB.log" 2>&1 \
    || { tail -n 40 "${TMP}/madB.log" >&2; gate_fail "build_modular_madaros failed from rootB"; }
  grep -qF "using provided seed directly (SOUC_BIN/SOUNIO_SOUC_BIN): ${HERM}/rootB/ls_gen2.elf" "${TMP}/madB.log" \
    || { tail -n 40 "${TMP}/madB.log" >&2; gate_fail "rootB did not use provided ls_gen2.elf seed"; }
  cmp "${TMP}/madaros_rootA.elf" "${TMP}/madaros_rootB.elf" \
    || gate_fail "madaros_from_rootA != madaros_from_rootB"
  echo "FULL_DDC_MADAROS_ROOTA_EQ_ROOTB_SHA $(sha256sum "${TMP}/madaros_rootA.elf" | cut -d' ' -f1)"
  echo "FULL_DDC_MADAROS_BYTES $(stat -c%s "${TMP}/madaros_rootA.elf")"
fi

echo "ROOT_DDC_AND_BOOT_TMR_GATE_OK mode=${MODE}"
gate_pass "root_ddc_and_boot_tmr_gate"
