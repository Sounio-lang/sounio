#!/usr/bin/env bash
# Default: exercise the normalized checker kernel with the resolved compiler.
# --language additionally requires the temporal front end and native lowering.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $# == 0 || ( $# == 1 && $1 == --language ) ]] || exit 2
source scripts/lib/gate_assert.sh
gate_name robust_many
source scripts/lib/resolve_souc.sh
sounio_require_souc
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export SOUNIO_STDLIB_PATH="$PWD/stdlib" LC_ALL=C LEAN_PATH="$tmp"
lean4() { (cd formal && "${LEAN_BIN:-lean}" "$@"); }
version=$(sed 's/.*:v//' formal/lean-toolchain)
lean4 --version
bash scripts/ci/filtration_prefix_gate.sh --proof
"$SOUC_BIN" --version
sha256sum self-hosted/check/robust_precision.sio formal/RobustMany.lean formal/RobustBox.lean tests/compiler/robust_many/*.sio
[[ $(lean4 --version) == "Lean (version $version,"* ]]
lean4 -DwarningAsError=true -o "$tmp/RobustMany.olean" RobustMany.lean | tee "$tmp/audit"
require_nonempty_file "$tmp/audit"
[[ $(count_matches "^'RobustMany\." "$tmp/audit") == 17 ]]
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/audit"; then exit 1; fi
printf 'import RobustMany\n#eval RobustMany.table "%s"\n' "$tmp" >"$tmp/Table.lean"
lean4 "$tmp/Table.lean"
require_nonempty_file "$tmp/cases"
bash scripts/ci/temporal_precision_gate.sh --oracle "$tmp"
lean4 -DwarningAsError=true -o "$tmp/RobustBox.olean" RobustBox.lean | tee "$tmp/box-audit"
[[ $(count_matches "^'RobustBox\." "$tmp/box-audit") == 13 ]]
if grep -Eq 'sorryAx|Lean.ofReduceBool' "$tmp/box-audit"; then exit 1; fi
mkdir "$tmp/boxes"
printf 'import RobustBox\n#eval RobustBox.table "%s/boxes"\n' "$tmp" >"$tmp/Box.lean"
lean4 "$tmp/Box.lean"
bash scripts/ci/temporal_precision_gate.sh --box --oracle "$tmp/boxes"
[[ $(wc -l <"$tmp/cases") == 36 ]]
src=tests/compiler/robust_many
cp self-hosted/check/robust_precision.sio "$tmp/"
cp "$src/solver.sio" "$tmp/"
"$SOUC_BIN" check "$tmp/solver.sio"
# Hold the original controls fixed. Generate the remaining calls from
# the oracle's contract descriptions, never from its answers.
sed '/^    0$/,$d' "$src/solver.sio" >"$tmp/grid.sio"
head -n1 "$tmp/case0.expected" | cut -d' ' -f3- >"$tmp/want"
printf '450\n451\n' >>"$tmp/want"
while read -r i shared cap rho budget args; do
    [[ $i != 0 ]] || continue
    rho=${rho//RhoP/}
    rho=${rho//RhoN/0-}
    IFS=, read -r rms p q r <<<"$args"
    printf '    solve_case(%s,%s,%s,%s,%s,%s,%s,%s,0)\n' "$shared" "$cap" "$rho" "$rms" "$budget" "$p" "$q" "$r" >>"$tmp/grid.sio"
    head -n1 "$tmp/case$i.expected" | cut -d' ' -f3- >>"$tmp/want"
done <"$tmp/cases"
printf '    0\n}\n' >>"$tmp/grid.sio"
[[ $(wc -l <"$tmp/want") == 38 ]]
"$SOUC_BIN" build "$tmp/grid.sio" -o "$tmp/grid"
timeout 60 "$tmp/grid" >"$tmp/got"
require_nonempty_file "$tmp/got"
diff -u "$tmp/want" "$tmp/got"
# Compare outstanding mappings across identical runs differing only in
# solve count. The runtime reserves virtual memory before entering main,
# so a fixed process address-space limit would also test startup.
if [[ ${ROBUST_TRACE:-0} == 1 ]]; then
    for count in 1 4096; do
        sed "s/trial < 4096/trial < $count/" "$tmp/solver.sio" >"$tmp/loop.sio"
        "$SOUC_BIN" build "$tmp/loop.sio" -o "$tmp/loop"
        timeout 60 strace -qq -e mmap,munmap -o "$tmp/$count.trace" "$tmp/loop" >"$tmp/$count.out"
        require_nonempty_file "$tmp/$count.trace"
        awk '/^mmap\(/ && !/= -1/ {up++} /^munmap\(/ && /= 0$/ {down++}
            END {if (!up || !down) exit 1; print up-down}' "$tmp/$count.trace" >"$tmp/$count.balance"
    done
    diff -u "$tmp/1.out" "$tmp/4096.out"
    diff -u "$tmp/1.balance" "$tmp/4096.balance"
    echo "ROBUST_MANY_WORKSPACE_OK balance=$(cat "$tmp/1.balance")"
fi
if [[ ${ROBUST_ARM64:-0} == 1 ]]; then
    "$SOUC_BIN" build "$tmp/grid.sio" --target aarch64-linux -o "$tmp/arm"
    timeout 60 qemu-aarch64 "$tmp/arm" >"$tmp/arm.got"
    diff -u "$tmp/want" "$tmp/arm.got"
    echo 'ROBUST_MANY_ARM64_OK'
fi
echo 'ROBUST_MANY_KERNEL_OK plans=36 fields=9 controls=2 dimensions=3,4,17,33'
if [[ $# == 1 ]]; then
    bash scripts/ci/filtration_prefix_gate.sh
    bash scripts/ci/temporal_precision_gate.sh
    bash scripts/ci/temporal_precision_gate.sh --box
    echo 'ROBUST_MANY_LANGUAGE_OK histories=144 rejected=E450'
fi
