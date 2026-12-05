#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
MADAROS_RAW_BIN=$(realpath "${MADAROS_RAW_BIN:?pin current-source Madaros}")
export MADAROS_RAW_BIN
[[ -x "$MADAROS_RAW_BIN" ]]
unset SOUC_BIN SOUNIO_SOUC_BIN SOUNIO_MADAROS_BIN SOUNIO_SOUC_ENGINE
export SOUNIO_STDLIB_PATH="$root/stdlib"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work"
refusal() {
  local expected=$1 rc=0
  shift
  timeout 60 "$root/bin/souc" "$@" > output 2>&1 || rc=$?
  if ((rc == 0 || rc >= 124)) || ! grep -Fq "$expected" output; then
    cat output >&2
    echo "$*: expected refusal '$expected', observed rc=$rc" >&2
    return 1
  fi
}
refusal 'missing subcommand' pkg
refusal 'unknown subcommand' pkg nosuchverb
refusal 'missing package name' install
for cmd in help self-test info; do timeout 60 "$root/bin/souc" pkg "$cmd"; done
timeout 60 "$root/bin/souc" install example@1.0.0
echo 'PKG_DISPATCH_USAGE_GATE_OK: 3 refusals and 4 controls'
