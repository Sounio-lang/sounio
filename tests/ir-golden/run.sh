#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

SOUC="${SOUC:-$ROOT_DIR/bin/souc}"
UPDATE="${IR_GOLDEN_UPDATE:-0}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/sounio-ir-golden.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

if [[ ! -x "$SOUC" ]]; then
    echo "FAIL: souc is not executable: $SOUC" >&2
    exit 2
fi

capture() {
    local name="$1"
    local source="$ROOT_DIR/tests/ir-golden/${name}.sio"
    local golden="$ROOT_DIR/tests/ir-golden/${name}.ir"
    local raw="$WORK/${name}.raw"
    local normalized="$WORK/${name}.ir"
    local elf="$WORK/${name}.elf"

    [[ -f "$source" ]] || { echo "FAIL: missing fixture: $source" >&2; exit 2; }

    if ! SOUNIO_STDLIB_PATH="$ROOT_DIR/stdlib" SOUNIO_NV2_IR_TRACE=1 \
        "$SOUC" build "$source" -o "$elf" >"$raw" 2>&1; then
        echo "FAIL: compiler rejected $source" >&2
        sed -n '1,120p' "$raw" >&2
        exit 1
    fi

    awk '/^NV2_IR / { print }' "$raw" >"$normalized"
    [[ -s "$normalized" ]] || { echo "FAIL: no NV2_IR trace for $name" >&2; exit 1; }

    if [[ "$UPDATE" == "1" ]]; then
        cp "$normalized" "$golden"
        echo "UPDATED $golden"
    elif [[ ! -f "$golden" ]]; then
        echo "FAIL: missing golden: $golden (run IR_GOLDEN_UPDATE=1 bash tests/ir-golden/run.sh)" >&2
        exit 1
    elif ! diff -u "$golden" "$normalized"; then
        echo "FAIL: IR golden mismatch: $name" >&2
        exit 1
    fi

    echo "PASS $name"
}

capture variance_shadow_f64
capture variance_shadow_int

echo "IR golden snapshots: PASS"
