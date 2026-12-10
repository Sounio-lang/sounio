#!/usr/bin/env bash
# Independent C++23 reference arm for venlafaxine XR Cases 10-13.
#
# The numerical claim clock is the C++23 oracle, not Node.  The dissertation
# gate supplies the Sounio log and performs the cross-engine comparisons; this
# helper owns the compiler/runtime receipt and the C++ output contract.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

OUT_DIR="${OUT_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/sounio-vfx-cpp23.XXXXXX")}"
if [[ -z "${VFX_CPP_LOG:-}" ]]; then
  trap 'rm -rf -- "$OUT_DIR"' EXIT
fi

CXX_BIN="${CXX:-g++}"
TWIN_SRC="tests/oracles/darwin_pbpk/venlafaxine_xr_twin.cpp"
TWIN_BIN="$OUT_DIR/venlafaxine_xr_twin"
VFX_CPP_LOG="${VFX_CPP_LOG:-$OUT_DIR/vfx_cpp23.txt}"

"$CXX_BIN" --version | head -n 1
"$CXX_BIN" -std=c++23 -O2 -Wall -Wextra -Werror "$TWIN_SRC" -o "$TWIN_BIN"
"$TWIN_BIN" > "$VFX_CPP_LOG" 2>&1

grep -Fxq 'DISSERTATION_PBPK28_VENLAFAXINE_PARITY_DONE' "$VFX_CPP_LOG"
[[ "$(grep -c '^VPARENT|cavg=' "$VFX_CPP_LOG")" -eq 168 ]]
[[ "$(grep -c '^VODV|cavg=' "$VFX_CPP_LOG")" -eq 168 ]]
[[ "$(grep -c '^VMATRIX|rel=' "$VFX_CPP_LOG")" -eq 12 ]]
[[ "$(grep -c '^VSS|dt=' "$VFX_CPP_LOG")" -eq 2 ]]
grep -Fxq 'VSS|certified=1' "$VFX_CPP_LOG"

echo "VENLAFAXINE_CPP23_TWIN_PASS"
