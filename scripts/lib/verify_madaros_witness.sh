# Source after scripts/lib/gate_assert.sh.
# The runtime witness may be byte-identical to the packaged compiler.
verify_madaros_witness() {
  local root=$1 binary=$2 prebuilt=$3
  shift 3
  if [[ $# == 1 ]]; then
    bash "$root/scripts/ci/stdlib_deep_compiler_receipt.sh" verify "$root" "$1" "$(git -C "$root" rev-parse HEAD)" >/dev/null \
      || gate_fail "current-source compiler receipt does not verify against this checkout"
    cmp -s "$binary" "$1/madaros.elf" \
      || gate_fail "runtime witness ELF differs from the verified compiler"
  elif [[ $# != 0 ]]; then
    gate_fail "expected at most one current-source compiler receipt directory"
  elif [[ -f "$prebuilt" ]] && cmp -s "$binary" "$prebuilt"; then
    gate_fail "matching prebuilt requires a verified current-source compiler receipt"
  fi
}
