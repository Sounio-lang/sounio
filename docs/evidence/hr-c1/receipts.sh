#!/usr/bin/env bash
# Recompute the historical input keys with the unmodified HR12 receipt gate.
set -euo pipefail
test "$(git rev-parse HEAD)" = 932d54eded455168c9eace41c572b67d9b1c0583
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
git init --bare -q "$tmp"
git rev-parse --path-format=absolute --git-path objects >"$tmp/objects/info/alternates"
export GEN2_RECEIPT_GATE_ROOT="$tmp"
printf 'job\tinputs_key\tcommit_inputs\n'
while IFS=$'\t' read -r range job commit sha receipt report; do
    if [[ "$job" == job ]]; then continue; fi
    git -C "$tmp" update-ref --no-deref HEAD "$commit"
    mkdir -p "$tmp/$(dirname "$receipt")"
    git show "HEAD:$receipt" >"$tmp/$receipt"
    if ! bash scripts/ci/gen2_receipt_gate.sh >"$tmp/log" 2>&1; then
        cat "$tmp/log" >&2
        exit 1
    fi
    grep -q "job=$job .*commit_inputs=verified" "$tmp/log"
    printf '%s\t%s\tverified\n' "$job" "$(basename "$receipt" .receipt)"
done <"$here/../hr-c0/receipts.tsv"
