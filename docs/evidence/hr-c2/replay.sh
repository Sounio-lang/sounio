#!/usr/bin/env bash
# From the integrated checkout, point to a current-source ELF and external logs.
set -eo pipefail
: "${MADAROS_RAW_BIN:?rebuilt compiler}" "${LOGS:?fresh log path}"
test -x "$MADAROS_RAW_BIN"
mkdir "$LOGS"
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUNIO_MADAROS_NOCACHE=1 MADAROS_VMEM_LIMIT_KB=unlimited
export SOUNIO_MADAROS_BIN="$MADAROS_RAW_BIN" SOUNIO_TEST_SOUC_BIN="$MADAROS_RAW_BIN"
ulimit -Ss 1048576
source scripts/lib/resolve_souc.sh
sha256sum "$MADAROS_RAW_BIN" > "$LOGS/compiler.sha256"
rc=0
run_check() {
    local name=$1
    shift
    if "$@" >"$LOGS/$name.log" 2>&1; then
        echo "$name PASS"
    else
        echo "$name FAIL"
        rc=1
    fi
}
run_check global_store bash scripts/ci/madaros_global_store_barrier_gate.sh
for name in adr037_reversible_calculus adr037_fpga_u250_reversible_hls adr044_spatial_reproducible_fpga; do
    run_check "$name" bash "scripts/ci/${name}_gate.sh" --require-pass
done
for name in hr63_reversible_batch hr102_persistent hr104_session hr104_lean hr110_lean \
    hr111_ir hr112_contracts hr113_inverse hr114_affine hr115_recovery hr116_pipeline \
    hr117_packed hr118 hr119_storage hr120; do
    run_check "$name" bash "scripts/ci/${name}_gate.sh"
done
run_check adr037_r3_dual_ptx_gate bash scripts/ci/adr037_r3_dual_ptx_gate.sh --require-pass
run_check adr038_selective_inference_gate bash scripts/ci/adr038_selective_inference_gate.sh --require-pass
run_check adr039_anytime_rung3_num_gate bash scripts/ci/adr039_anytime_rung3_num_gate.sh --require-pass
run_check adr040_native_epistemic_and_64k_trial_gate bash scripts/ci/adr040_native_epistemic_and_64k_trial_gate.sh --require-pass
run_check adr041_noncommutative_triad_gate bash scripts/ci/adr041_noncommutative_triad_gate.sh --require-pass
run_check adr042_closed_loop_cybernetic_gate bash scripts/ci/adr042_closed_loop_cybernetic_gate.sh --require-pass
run_check adr043_reversible_affine_doob_gate bash scripts/ci/adr043_reversible_affine_doob_gate.sh --require-pass
run_check adr045_structure_constant_algebra_cert_gate bash scripts/ci/adr045_structure_constant_algebra_cert_gate.sh --require-pass
run_check adr046_linear_continuation_multiplicity_gate bash scripts/ci/adr046_linear_continuation_multiplicity_gate.sh --require-pass
run_check adr047_triad_integrity_gate bash scripts/ci/adr047_triad_integrity_gate.sh --require-pass
run_check adr048_zero_axiom_dot_syndrome_gate bash scripts/ci/adr048_zero_axiom_dot_syndrome_gate.sh --require-pass
run_check adr049_epistemic_silicon_triad_gate bash scripts/ci/adr049_epistemic_silicon_triad_gate.sh --require-pass
run_check factor_reference_gate bash scripts/ci/factor_reference_gate.sh
run_check fpga_souc_target_gate bash scripts/ci/fpga_souc_target_gate.sh
run_check check_workflow_script_refs bash scripts/dev/check_workflow_script_refs.sh
sha256sum -c "$LOGS/compiler.sha256" >&2
exit "$rc"
