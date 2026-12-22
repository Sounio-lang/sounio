#!/usr/bin/env bash
# Run in a clean, detached checkout of the frozen lane. Keep logs outside it.
set -eo pipefail
: "${MADAROS_RAW_BIN:?absolute path to HR12.0 gen2}" "${LOGS:?external log directory}"
test "$(git rev-parse HEAD)" = 932d54eded455168c9eace41c572b67d9b1c0583
test -z "$(git status --porcelain)"
echo "3d7221540fe1bb0f130014f742147a65821408a5d0d286fd97150cfa6a71f240  $MADAROS_RAW_BIN" | sha256sum -c -
mkdir -p "$LOGS"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN"
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
rc=0
for g in gen2_receipt hr63_reversible_batch hr102_persistent hr104_session hr104_lean hr110_lean \
    hr111_ir hr112_contracts hr113_inverse hr114_affine hr115_recovery hr116_pipeline \
    hr117_packed hr118 hr119_storage hr120; do
    if bash "scripts/ci/${g}_gate.sh" >"$LOGS/$g.log" 2>&1; then
        echo "$g PASS"
    else
        echo "$g FAIL"
        rc=1
    fi
done
exit "$rc"
