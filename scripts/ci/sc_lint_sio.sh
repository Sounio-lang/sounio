#!/usr/bin/env bash
# Compare the driver's stdout byte-for-byte, including the terminating LF.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
driver=${SC_LINT_DRIVER:-}
if [[ -z $driver ]]; then
    source scripts/lib/resolve_souc.sh
    export SOUNIO_SOUC_ENGINE=madaros
    ulimit -s unlimited
    driver=$work/lint
    "$SOUC_BIN" build self-hosted/sc_lint_driver.sio -o "$driver" >&2
fi
total=0
agree=0
for file in tests/sc_generic/*.scg; do
    ((total+=1))
    if "$driver" "$file" > "$work/actual" && cmp -s "$work/actual" "${file%.scg}.expect"; then
        printf 'PASS %s\n' "${file##*/}"
        ((agree+=1))
    else
        printf 'FAIL %s expected=%q actual=%q\n' "${file##*/}" "$(<"${file%.scg}.expect")" "$(<"$work/actual")"
    fi
done
printf 'agreement %d/%d\n' "$agree" "$total"
[[ $agree -eq $total && $total -gt 0 ]]

# Integer coefficients use the mathematical integer domain. A nonzero
# coefficient congruent to zero modulo 2^64 must keep its Knightian term.
printf 'refused E314\n' > "$work/expected"
"$driver" tests/compiler/sc_core_lint/integer_release.scg > "$work/actual"
diff -u "$work/expected" "$work/actual"

# An inverted interval is local to its expression. Conflicting declarations
# of one name precede every item, including when their identities differ.
for case in global_bounds_order:E314 local_bounds_order:E315; do
    printf 'refused %s\n' "${case#*:}" > "$work/expected"
    "$driver" "tests/compiler/sc_core_lint/${case%:*}.scg" > "$work/actual"
    diff -u "$work/expected" "$work/actual"
done
