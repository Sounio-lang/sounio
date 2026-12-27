#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${SOUNIO_TEST_SOUC_BIN:?set the current-source Madaros executable}"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export SOUNIO_MADAROS_AVAILABLE=1
cat > "$work/cases" <<'CASES'
tests/run-pass/f64_expression_class_audit.sio
tests/run-pass/madaros_f64_array_from_locals.sio
tests/run-pass/madaros_f64_array_repeat_local.sio
tests/run-pass/madaros_fn_ptr_param_tuple_array_mask.sio
tests/run-pass/madaros_fn_returning_fn_tuple_array_mask.sio
tests/run-pass/madaros_local_shadow_global_precedence.sio
tests/run-pass/madaros_tuple_f64_array_destructure.sio
tests/run-pass/madaros_tuple_f64_array_direct_projection.sio
tests/run-pass/madaros_tuple_f64_array_hash_collision.sio
tests/run-pass/madaros_tuple_f64_array_impl_method.sio
CASES
bash scripts/run_sio_test_suite.sh --test-list "$work/cases" --jobs 2 --verbose | tee "$work/results"
grep -Eq '^ *Pass: 10$' "$work/results"
grep -Eq '^ *Skip: 0$' "$work/results"
