#!/usr/bin/env bash
set -eo pipefail
: "${MADAROS_RAW_BIN:?rebuilt compiler}" "${LOGS:?fresh log path}"
test -x "$MADAROS_RAW_BIN"
export SOUNIO_MADAROS_AVAILABLE=1 SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN"
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_STDLIB_PATH="$PWD/stdlib"
export SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
ulimit -Ss 1048576
mkdir "$LOGS"
for test in madaros_array_record_capture madaros_aggregate_copy_residual madaros_let_field_source_no_alias; do
    SOUNIO_TEST_RESULTS_DIR="$LOGS/$test" bash scripts/run_sio_test_suite.sh \
        --filter-exact "$test.sio" --jobs 1 --verbose >"$LOGS/$test.log" 2>&1
    cat "$LOGS/$test"/result_*.json
done
