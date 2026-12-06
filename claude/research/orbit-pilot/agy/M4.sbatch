#!/usr/bin/env bash
#SBATCH --job-name=orbit-agy-M4
#SBATCH --no-requeue
#SBATCH --partition=cpu-hpc
#SBATCH --qos=selfcompile
#SBATCH --exclude=dl380p-dl380p-proxmox,gpuorangefs-5860-proxmox
#SBATCH --cpus-per-task=16
#SBATCH --mem=90G
#SBATCH --time=12:00:00
#SBATCH --chdir=/tmp
#SBATCH --output=/tmp/orbit-agy-M4-%j.out
#SBATCH --error=/tmp/orbit-agy-M4-%j.err
#
# Madaros Bootstrap Orbit Pilot -- Arm M4
# Commit under test: main f97c1e5c0f78b8c35ae2059871039db2f9772acf
# Arm mutation: Semantic defect in emit_builtin_read_file (codegen_x86_linux.sio:8496-8498): prepends '\n' (0x0a) at buf[0] and shifts payload +1
# Patch sha256: 51f6113010fb5e52639537107eb002c94da5beac1fcbc58dc9b8f6ad9d8ae0c6
# Corpus list (200 run-pass programs, seed orbit-pilot-agy-seed-20261205) sha256: 3d33b8179d89011c49073d9dad112266528cf6d7f9478a1094e4d93a3422812e
# Slicers embedded: orbit_slice.cpp (dc2af42296bcd35348bfc4ecfa50704cb17b5076b7198d1d3d471fa6d459db22), orbit_slice.sio (eac3601be41dceafe8e241c5202cae4a6aa5f043205a4c453d562f117616fee4)
#
# MODEL (registered prior to execution):
#   Seed (lean_single-derived) compiles S' -> gen1 computing [[S']].
#   Orbits are measured across self-compilations gen2..gen7 (gen1==gen2 is NOT the property).
#   Orbit extends past gen2 only if the defect in S' is triggered on compile path E.
#   Measured sets on M0 build: |T_S_all|=19, |T_S_live|=18, |E|=7 (lexer/frontend/compiler paths), |T_C|=0
# PREDICTIONS:
# P0 holds. P5: gen1 (seed read_file) compiles S' -> [[S']] correctly and passes corpus where M0 passes; gen2 uses buggy read_file while compiling main.sio so embedded source-line strings shift +1 -> gen2 != gen3, and gen2 fails corpus programs (e.g. drift_gate_second_order_mean.sio, which ends in '}' without trailing newline).
# FALSIFIERS:
#   gen2 == gen3 (bug never triggered along E); gen1 fails corpus where M0 passes; gen2 passes every program M0 passes.
#
set -uo pipefail
ARM="M4"
HEAD_FULL="f97c1e5c0f78b8c35ae2059871039db2f9772acf"
PATCH_SHA="51f6113010fb5e52639537107eb002c94da5beac1fcbc58dc9b8f6ad9d8ae0c6"
CORPUS_SHA="3d33b8179d89011c49073d9dad112266528cf6d7f9478a1094e4d93a3422812e"
SLICE_CPP_SHA="dc2af42296bcd35348bfc4ecfa50704cb17b5076b7198d1d3d471fa6d459db22"
SLICE_SIO_SHA="eac3601be41dceafe8e241c5202cae4a6aa5f043205a4c453d562f117616fee4"
SELF="$0"
REMOTE="https://github.com/Sounio-lang/sounio.git"
JOB="${SLURM_JOB_ID:-manual}"
WORK="/tmp/orbit-agy-${ARM}-${JOB}"
OUT="/orangefs/training/claude/orbit-agy/out-${ARM}-${JOB}"
CA="$WORK/ca.crt"

worst_rc=0
censor_seq=0
track_rc() { local r="$1"; (( r > worst_rc )) && worst_rc="$r"; }
next_censor() { censor_seq=$((censor_seq + 1)); printf 'CENSORED_TIMEOUT_%s_J%s_S%s' "$ARM" "$JOB" "$censor_seq"; }
rec() { srun --ntasks=1 --cpus-per-task=1 --mem=0 --job-name="$1" true < /dev/null > /dev/null 2>&1 || true; }
tag() { echo "$*" | tr -c 'A-Za-z0-9_.:=+-' '_' | cut -c1-110; }
sha() { [[ -s "$1" ]] && sha256sum "$1" | cut -c1-64 || echo none; }
publish() {
  mkdir -p "$OUT" 2>/dev/null || return 0
  cp -f "$WORK"/*.out "$WORK"/*.err "$WORK"/*.tbl "$WORK"/*.map "$WORK"/*.txt "$OUT"/ 2>/dev/null || true
  cp -rf "$WORK/corpus_logs" "$OUT"/ 2>/dev/null || true
  cp -f "/tmp/orbit-agy-${ARM}-${JOB}.out" "$OUT/slurm.out" 2>/dev/null || true
  cp -f "/tmp/orbit-agy-${ARM}-${JOB}.err" "$OUT/slurm.err" 2>/dev/null || true
  true
}
cleanup() { publish; rm -rf "$WORK" 2>/dev/null || true; }
trap cleanup EXIT
die() { local r=$?; (( r == 0 )) && r=2; track_rc "$r"; rec "r-${ARM}-abort-$(tag "$*")"; exit "$worst_rc"; }

mkdir -p "$WORK/home" "$WORK/corpus_logs" || die mkdir
export HOME="$WORK/home" XDG_CACHE_HOME="$WORK/home/.cache"
awk 'f { print } /^__CA_BUNDLE__$/ { f = 1 }' "$SELF" > "$CA"
grep -q 'BEGIN CERTIFICATE' "$CA" 2>/dev/null || cp /etc/ssl/certs/ca-certificates.crt "$CA" 2>/dev/null || die no_CA
rec "r-${ARM}-node-$(tag "$(hostname)")-cpus$(nproc)"

# Unpack inline payloads and verify SHA-256 integrity
cat <<'__ORBIT_END_CORPUS_200__' > "$WORK/corpus_200.txt"
tests/run-pass/solver_portfolio_lorenz_i256_step2_taylor2_local_flowpipe_proof_v127_tiny.sio
tests/run-pass/ffi_system_array_arg.sio
tests/run-pass/smt_farkas_microkernel_imported.sio
tests/run-pass/solver_portfolio_lorenz_i256_step4_taylor2_radius_artifact_v87_tiny.sio
tests/run-pass/solver_portfolio_lorenz_i256_step_v13_tiny.sio
tests/run-pass/lorenz_i256_step3_taylor2_radius_artifact_imported.sio
tests/run-pass/drift_gate_second_order_mean.sio
tests/run-pass/knowledge_i64_struct_field_value_2504.sio
tests/run-pass/madaros_flat_arg_dep_reset.sio
tests/run-pass/kl1_println_computed_local.sio
tests/run-pass/uncertain_octonion_auto.sio
tests/run-pass/trait_bound_uninstantiated_body.sio
tests/run-pass/lorenz_i256_range_budget_tiny.sio
tests/run-pass/sedenion_seam_bridge.sio
tests/run-pass/f128_v0e55_language_struct_fields.sio
tests/run-pass/lorenz_i256_step1_taylor2_time_slab_containment_tiny.sio
tests/run-pass/lorenz_i256_division_witness_tiny.sio
tests/run-pass/solver_portfolio_lorenz_i256_step2_taylor2_local_flowpipe_proof_v127_imported.sio
tests/run-pass/kernel_replay_evidence_router_imported.sio
tests/run-pass/global_array_element_list_call_args.sio
tests/run-pass/ontology_generated_hpo_types.sio
tests/run-pass/lorenz_i256_trajectory5_manifest_imported.sio
tests/run-pass/lorenz_i256_step2_taylor2_time_slab_containment_tiny.sio
tests/run-pass/generic_struct_return_structf.sio
tests/run-pass/lorenz_i256_y_derivative_bounded_bridge_tiny.sio
tests/run-pass/cd_exact_rational_concrete.sio
tests/run-pass/darwin_venlafaxine_formation_sink_implicit.sio
tests/run-pass/test_convex.sio
tests/run-pass/lorenz_i256_step3_step4_local_flowpipe_bridge_tiny.sio
tests/run-pass/lorenz_i256_step2_step3_local_flowpipe_bridge_tiny.sio
tests/run-pass/lorenz_i256_cover_child4_validation_core_tiny.sio
tests/run-pass/ontology_typed_bridge_phys.sio
tests/run-pass/lorenz_i256_step6_proof_trace_skeleton_imported.sio
tests/run-pass/global_homonym_reexport_diamond.sio
tests/run-pass/lorenz_ball_fixed_policy_chain_tiny.sio
tests/run-pass/solver_portfolio_lorenz_i256_step6_z_margin_repair_v60_tiny.sio
tests/run-pass/physics_entropy_covariance_status.sio
tests/run-pass/g2_bridge_pipeline.sio
tests/run-pass/global_array_element_list_init.sio
tests/run-pass/array_elem_field_store.sio
tests/run-pass/f128_v0e5_softfloat_add_sub.sio
tests/run-pass/viz_weighted_inference.sio
tests/run-pass/native_reloc_unknown_kind_refuses.sio
tests/run-pass/darwin_pbpk28_portal_first_pass.sio
tests/run-pass/decide_el_inferred.sio
tests/run-pass/lorenz_i256_step2_taylor2_point_time_slab_containment_imported.sio
tests/run-pass/solver_portfolio_lorenz_i256_step2_taylor2_response_envelope_v115_tiny.sio
tests/run-pass/darwin_pbpk_tsit5_public_surface.sio
tests/run-pass/global_array_element_list_constfold.sio
tests/run-pass/solver_portfolio_lorenz_i256_step3_taylor2_response_envelope_v100_imported.sio
tests/run-pass/graph_laplacian_path.sio
tests/run-pass/solver_portfolio_lorenz_i256_step5_taylor2_point_time_slab_containment_v69_tiny.sio
tests/run-pass/madaros_module_qualified_call_module_name_collision.sio
tests/run-pass/ontology_multiple_disjoint_known_failure.sio
tests/run-pass/solver_portfolio_lorenz_i256_step5_taylor2_replay_executor_v77_tiny.sio
tests/run-pass/struct_array_elem_method_dispatch.sio
tests/run-pass/stdlib_deep_checked_log_slots.sio
tests/run-pass/madaros_gum_fo_offdiag_independent.sio
tests/run-pass/tmp_float_to_int_negexpr_witness.sio
tests/run-pass/solver_portfolio_lorenz_i256_step1_taylor2_local_flowpipe_seed_v128_tiny.sio
tests/run-pass/linear_correct_consume.sio
tests/run-pass/solver_portfolio_lorenz_i256_step6_taylor2_local_containment_obligation_v63_imported.sio
tests/run-pass/propagate_epistemic_exp.sio
tests/run-pass/tuple_one_slot_struct_borrow.sio
tests/run-pass/knowledge_struct_field_ok.sio
tests/run-pass/a64_ref_field_option_borrow.sio
tests/run-pass/tuple_element_borrow.sio
tests/run-pass/clinical_shift_robust_risk_transport_native_witness.sio
tests/run-pass/knowledge_i64_function_return_value_2504.sio
tests/run-pass/epistemic_pbpk_multidrug.sio
tests/run-pass/madaros_region_reclaim_loop.sio
tests/run-pass/lorenz_taylor2_remainder_imported.sio
tests/run-pass/lorenz_i256_projection_directed_rounding_imported.sio
tests/run-pass/clinical_proof_carrying_rebracketing_protocol_native_witness.sio
tests/run-pass/lorenz_i256_step2_step3_local_flowpipe_bridge_imported.sio
tests/run-pass/refinement_static.sio
tests/run-pass/madaros_gum_fo_impure_ctor.sio
tests/run-pass/raw_mut_array_field.sio
tests/run-pass/algebra_g2_invariants_import.sio
tests/run-pass/lorenz_taylor2_adaptive_step_decision_imported.sio
tests/run-pass/lorenz_i256_step4_taylor2_local_containment_obligation_tiny.sio
tests/run-pass/llvm_backend_hello.sio
tests/run-pass/lorenz_i256_step2_taylor2_local_flowpipe_proof_tiny.sio
tests/run-pass/lorenz_i256_step2_taylor2_proof_trace_skeleton_imported.sio
tests/run-pass/door1_many_locals_300.sio
tests/run-pass/madaros_gum_correlate_is_per_function.sio
tests/run-pass/claim_native_basic.sio
tests/run-pass/raw_mut_struct_field.sio
tests/run-pass/knowledge_field_array_value_named_twin.sio
tests/run-pass/uninit_decl_no_semicolon.sio
tests/run-pass/hypothesis_unregistered_warning.sio
tests/run-pass/madaros_module_same_struct_identical_copies.sio
tests/run-pass/sret_8field.sio
tests/run-pass/lorenz_i256_projection_certificate_envelope_tiny.sio
tests/run-pass/unit_same_add.sio
tests/run-pass/madaros_gum_correlate_negative_rho.sio
tests/run-pass/lorenz_i256_trajectory5_certificate_tiny.sio
tests/run-pass/arm64_kernel_named_param_identifier.sio
tests/run-pass/madaros_module_qualified_call_named_item_module_collision.sio
tests/run-pass/lorenz_i256_cover_child1_local_flowpipe_proof_skeleton_tiny.sio
tests/run-pass/lorenz_i256_step5_taylor2_enclosure_validator_guard_tiny.sio
tests/run-pass/fx4_resume.sio
tests/run-pass/ir_function_past_16384_instrs.sio
tests/run-pass/gum_interleaved_accumulator_32.sio
tests/run-pass/darwin_pop_epistemic_smoke.sio
tests/run-pass/solver_portfolio_lorenz_i256_step2_taylor2_remainder_obligation_v118_imported.sio
tests/run-pass/closure_generic_hof.sio
tests/run-pass/refinement_medical_dose.sio
tests/run-pass/solver_portfolio_v16_checker_family_coverage_tiny.sio
tests/run-pass/a64_macos_mapped_stack.sio
tests/run-pass/knowledge_octonion_structure.sio
tests/run-pass/unit_registry_derived_arithmetic.sio
tests/run-pass/multi_drug_aggregate_test.sio
tests/run-pass/madaros_str_slice_end_arg.sio
tests/run-pass/madaros_allocation_domain_cursors.sio
tests/run-pass/gtt_body_precision_param_usage.sio
tests/run-pass/viz_replay_deterministic.sio
tests/run-pass/kernel_basic.sio
tests/run-pass/cast_i8_sign_extends.sio
tests/run-pass/solver_portfolio_lorenz_i256_step3_taylor2_flowpipe_obligation_v111_tiny.sio
tests/run-pass/stats_correlation_permutation_reference.sio
tests/run-pass/madaros_gum_fo_deep_field.sio
tests/run-pass/epistemic_pbox_selftest.sio
tests/run-pass/print_int_multimodule.sio
tests/run-pass/viz_bar_geometry_reference.sio
tests/run-pass/solver_portfolio_lorenz_i256_step1_taylor2_local_flowpipe_seed_v128_imported.sio
tests/run-pass/parser_card_a_refinement_predicates.sio
tests/run-pass/lorenz_i256_cover_child1_local_flowpipe_preflight_imported.sio
tests/run-pass/f128_v0e54_language_params_abi.sio
tests/run-pass/span_field_not_int_val.sio
tests/run-pass/lrat_deletion_lifecycle_receipt_imported.sio
tests/run-pass/pbpk28_theta_closed_system_mass.sio
tests/run-pass/tuple_slot_forward_method_typed.sio
tests/run-pass/madaros_bss_zero_pages.sio
tests/run-pass/long_string_literal_call_arg.sio
tests/run-pass/global_array_i8_signed_element_list.sio
tests/run-pass/gum_so_struct_return_internal.sio
tests/run-pass/lorenz_i256_step5_taylor2_remainder_obligation_tiny.sio
tests/run-pass/solver_portfolio_lorenz_i256_step3_step4_local_flowpipe_bridge_v145_tiny.sio
tests/run-pass/stdlib_deep_viz_dynamic_fields.sio
tests/run-pass/compress_huffman_fixed.sio
tests/run-pass/lorenz_i256_step2_taylor2_local_flowpipe_seed_tiny.sio
tests/run-pass/lorenz_i256_cover_child1_validation_core_imported.sio
tests/run-pass/stdlib_deep_poisson_zero_likelihood.sio
tests/run-pass/lorenz_i256_step6_enclosure_projection_artifact_imported.sio
tests/run-pass/lorenz_i256_step4_taylor2_local_containment_obligation_imported.sio
tests/run-pass/knowledge_provenance_measured.sio
tests/run-pass/darwin_compartments_coronary_smc_smoke.sio
tests/run-pass/stats_multiple_qr_status.sio
tests/run-pass/viz_html_identity.sio
tests/run-pass/method_intrinsics_native.sio
tests/run-pass/dossier_smoke.sio
tests/run-pass/solver_portfolio_lorenz_i256_step1_taylor2_local_containment_obligation_v139_tiny.sio
tests/run-pass/lorenz_i256_y_step_bounded_bridge_tiny.sio
tests/run-pass/gum_correlate_channel_8_3545.sio
tests/run-pass/test_spectral.sio
tests/run-pass/stats_brown_forsythe_reference.sio
tests/run-pass/graphics_quality_colorbar_smoke.sio
tests/run-pass/gum_fo_correlation_and_call_variance_2776.sio
tests/run-pass/octonion_mul_test.sio
tests/run-pass/lorenz_i256_cover_child3_local_flowpipe_preflight_tiny.sio
tests/run-pass/madaros_spec_dce_hash_zero.sio
tests/run-pass/bignat_selftest.sio
tests/run-pass/solver_portfolio_lorenz_i256_cover_child0_axis_arithmetic_bundle_v164_imported.sio
tests/run-pass/lorenz_i256_step2_taylor2_time_slab_containment_imported.sio
tests/run-pass/special_functions.sio
tests/run-pass/solver_portfolio_lorenz_i256_step2_taylor2_enclosure_validator_guard_v123_imported.sio
tests/run-pass/lorenz_i256_step1_taylor2_completed_candidate_bundle_tiny.sio
tests/run-pass/lorenz_i256_step2_taylor2_enclosure_validator_guard_imported.sio
tests/run-pass/flt_suffix.sio
tests/run-pass/associator_field_octonion.sio
tests/run-pass/stdlib_deep_stats_count_profile_bootstrap.sio
tests/run-pass/sedenion_ker_intersect.sio
tests/run-pass/solver_portfolio_lorenz_i256_step6_taylor2_flowpipe_obligation_v65_imported.sio
tests/run-pass/madaros_gum_fo_mutual.sio
tests/run-pass/trait_basic.sio
tests/run-pass/solver_portfolio_lorenz_i256_trajectory_v16_imported.sio
tests/run-pass/global_homonym_named_import_order.sio
tests/run-pass/parser_condition_struct_literal_restriction.sio
tests/run-pass/sedenion_zero_divisor_demo.sio
tests/run-pass/lorenz_i256_projection_margin_imported.sio
tests/run-pass/circ28_distribution_spectrum_b.sio
tests/run-pass/solver_portfolio_lorenz_i256_step5_taylor2_time_slab_containment_v80_tiny.sio
tests/run-pass/lrat_chain_checker_tiny.sio
tests/run-pass/solver_portfolio_lorenz_i256_step1_step2_local_flowpipe_bridge_v143_imported.sio
tests/run-pass/rapamycin_kaxi_fuse_prior.sio
tests/run-pass/solver_portfolio_lorenz_i256_step1_taylor2_replay_executor_v137_imported.sio
tests/run-pass/svg_plot_test.sio
tests/run-pass/gum_fo_recur_twin.sio
tests/run-pass/lorenz_i256_division_chain_two_step_tiny.sio
tests/run-pass/dissertation_midazolam_stdlib_smoke.sio
tests/run-pass/viz_poisson_offsets.sio
tests/run-pass/solver_portfolio_v16_acceptance_receipt_imported.sio
tests/run-pass/dissertation_pbpk28_parity_ref_olanzapine_smoker.sio
tests/run-pass/gtt_indirect_call_topology.sio
tests/run-pass/viz_regression_influence.sio
tests/run-pass/lorenz_i256_cover_child1_x_axis_validation_witness_tiny.sio
tests/run-pass/lorenz_i128_ball_five_step.sio
tests/run-pass/knowledge_input_lowercase_ident.sio
tests/run-pass/gum_container_numeric_value_control.sio
__ORBIT_END_CORPUS_200__
[[ "$(sha "$WORK/corpus_200.txt")" == "$CORPUS_SHA" ]] || die corpus_sha_mismatch
cat <<'__ORBIT_END_SLICE_CPP__' > "$WORK/orbit_slice.cpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Sha256 {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) {
        return (x >> n) | (x << (32u - n));
    }

    static std::string hash_hex(const uint8_t* data, size_t len) {
        std::array<uint32_t, 8> h = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
        size_t full_blocks = len / 64;
        std::array<uint32_t, 64> w{};

        auto compress = [&](const uint8_t* blk) {
            for (size_t t = 0; t < 16; t++) {
                w[t] = (static_cast<uint32_t>(blk[t * 4]) << 24) |
                       (static_cast<uint32_t>(blk[t * 4 + 1]) << 16) |
                       (static_cast<uint32_t>(blk[t * 4 + 2]) << 8) |
                       static_cast<uint32_t>(blk[t * 4 + 3]);
            }
            for (size_t t = 16; t < 64; t++) {
                uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
                uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
                w[t] = w[t - 16] + s0 + w[t - 7] + s1;
            }
            uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
            uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
            for (size_t t = 0; t < 64; t++) {
                uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
                uint32_t ch = (e & f) ^ ((~e) & g);
                uint32_t temp1 = hh + S1 + ch + K[t] + w[t];
                uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
                uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
                uint32_t temp2 = S0 + maj;
                hh = g; g = f; f = e; e = d + temp1;
                d = c; c = b; b = a; a = temp1 + temp2;
            }
            h[0] += a; h[1] += b; h[2] += c; h[3] += d;
            h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
        };

        for (size_t b = 0; b < full_blocks; b++) {
            compress(data + b * 64);
        }

        size_t rem = len - full_blocks * 64;
        std::array<uint8_t, 128> tail{};
        for (size_t i = 0; i < rem; i++) tail[i] = data[full_blocks * 64 + i];
        tail[rem] = 0x80u;
        size_t total_tail = (rem + 1 + 8 <= 64) ? 64 : 128;
        for (int b = 0; b < 8; b++) {
            tail[total_tail - 1 - b] = static_cast<uint8_t>((bit_len >> (b * 8)) & 0xffu);
        }
        compress(tail.data());
        if (total_tail == 128) compress(tail.data() + 64);

        static constexpr char hex[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; i++) {
            for (int nib = 0; nib < 8; nib++) {
                out[i * 8 + nib] = hex[(h[i] >> ((7 - nib) * 4)) & 0xfu];
            }
        }
        return out;
    }
};

static bool read_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return false;
    std::streamsize sz = ifs.tellg();
    if (sz < 0) return false;
    out.resize(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) return false;
    return true;
}

static uint16_t rd16(const std::vector<uint8_t>& b, size_t off) {
    return static_cast<uint16_t>(b[off]) | (static_cast<uint16_t>(b[off + 1]) << 8);
}

static uint32_t rd32(const std::vector<uint8_t>& b, size_t off) {
    return static_cast<uint32_t>(b[off]) |
           (static_cast<uint32_t>(b[off + 1]) << 8) |
           (static_cast<uint32_t>(b[off + 2]) << 16) |
           (static_cast<uint32_t>(b[off + 3]) << 24);
}

static uint64_t rd64(const std::vector<uint8_t>& b, size_t off) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= static_cast<uint64_t>(b[off + i]) << (i * 8);
    return v;
}

struct ElfTextInfo {
    uint64_t e_entry = 0;
    uint64_t text_vaddr = 0;
    uint64_t text_file_off = 0;
    uint64_t text_filesz = 0;
    uint64_t text_end = 0;
};

static bool parse_elf_text(const std::vector<uint8_t>& elf, ElfTextInfo& info, std::string& err) {
    if (elf.size() < 64) { err = "ELF too small"; return false; }
    if (elf[0] != 0x7f || elf[1] != 'E' || elf[2] != 'L' || elf[3] != 'F') { err = "Bad ELF magic"; return false; }
    if (elf[4] != 2 || elf[5] != 1) { err = "Not ELF64 little-endian"; return false; }
    info.e_entry = rd64(elf, 24);
    uint64_t e_phoff = rd64(elf, 32);
    uint16_t e_phentsize = rd16(elf, 54);
    uint16_t e_phnum = rd16(elf, 56);
    if (e_phentsize != 56) { err = "Unexpected e_phentsize"; return false; }
    if (e_phoff + static_cast<uint64_t>(e_phnum) * 56ULL > elf.size()) { err = "Program headers out of range"; return false; }

    bool found = false;
    for (uint16_t i = 0; i < e_phnum; i++) {
        size_t ph = static_cast<size_t>(e_phoff + static_cast<uint64_t>(i) * 56ULL);
        uint32_t p_type = rd32(elf, ph + 0);
        uint32_t p_flags = rd32(elf, ph + 4);
        if (p_type == 1 && (p_flags & 1u) != 0) {
            info.text_file_off = rd64(elf, ph + 8);
            info.text_vaddr = rd64(elf, ph + 16);
            info.text_filesz = rd64(elf, ph + 32);
            info.text_end = info.text_vaddr + info.text_filesz;
            found = true;
            break;
        }
    }
    if (!found) { err = "No executable PT_LOAD segment"; return false; }
    if (info.text_file_off + info.text_filesz > elf.size()) { err = "Text segment exceeds file"; return false; }
    return true;
}

struct SymEntry {
    uint64_t vaddr = 0;
    size_t orig_idx = 0;
    std::string name;
};

static bool parse_hex_u64(const std::string& s, uint64_t& out) {
    size_t i = 0;
    if (s.size() >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) i = 2;
    if (i >= s.size()) return false;
    uint64_t v = 0;
    for (; i < s.size(); i++) {
        char c = s[i];
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') d = static_cast<uint64_t>(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = static_cast<uint64_t>(c - 'A' + 10);
        else return false;
        v = (v << 4) | d;
    }
    out = v;
    return true;
}

static bool parse_symbol_map(const std::string& path, std::vector<SymEntry>& entries, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) { err = "Cannot open map file"; return false; }
    std::string line;
    size_t idx = 0;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t p = 0;
        while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
        if (p >= line.size()) continue;
        size_t q = p;
        while (q < line.size() && line[q] != ' ' && line[q] != '\t') q++;
        uint64_t vaddr = 0;
        if (!parse_hex_u64(line.substr(p, q - p), vaddr)) { err = "Bad hex vaddr in map"; return false; }
        while (q < line.size() && (line[q] == ' ' || line[q] == '\t')) q++;
        size_t r = line.size();
        while (r > q && (line[r - 1] == ' ' || line[r - 1] == '\t')) r--;
        if (q >= r) continue;
        entries.push_back({vaddr, idx++, line.substr(q, r - q)});
    }
    std::sort(entries.begin(), entries.end(), [](const SymEntry& a, const SymEntry& b) {
        if (a.vaddr != b.vaddr) return a.vaddr < b.vaddr;
        return a.orig_idx < b.orig_idx;
    });
    return true;
}

static std::string hex_u64(uint64_t v) {
    if (v == 0) return "0x0";
    static constexpr char hex[] = "0123456789abcdef";
    std::string s;
    while (v > 0) {
        s.push_back(hex[v & 0xfu]);
        v >>= 4;
    }
    std::reverse(s.begin(), s.end());
    return "0x" + s;
}

struct SlicedFn {
    std::string name;
    uint64_t start = 0;
    uint64_t size = 0;
    std::string sha256;
};

static bool slice_binary(const std::string& elf_path, const std::string& map_path,
                         ElfTextInfo& info, uint64_t& fn_region_end,
                         std::vector<SymEntry>& raw_syms, std::vector<SlicedFn>& out,
                         std::string& err) {
    std::vector<uint8_t> elf;
    if (!read_bytes(elf_path, elf)) { err = "Cannot read ELF"; return false; }
    if (!parse_elf_text(elf, info, err)) return false;
    if (!parse_symbol_map(map_path, raw_syms, err)) return false;

    if (!raw_syms.empty() && info.e_entry >= raw_syms.back().vaddr && info.e_entry <= info.text_end) {
        fn_region_end = info.e_entry;
    } else {
        fn_region_end = info.text_end;
    }

    out.clear();
    for (size_t i = 0; i < raw_syms.size(); i++) {
        uint64_t start = raw_syms[i].vaddr;
        uint64_t next_start = (i + 1 < raw_syms.size()) ? raw_syms[i + 1].vaddr : fn_region_end;
        if (start < info.text_vaddr || next_start > info.text_end || next_start < start) {
            err = "Symbol range out of text segment";
            return false;
        }
        uint64_t sz = next_start - start;
        if (sz == 0) continue;
        size_t file_off = static_cast<size_t>(info.text_file_off + (start - info.text_vaddr));
        std::string dig = Sha256::hash_hex(elf.data() + file_off, static_cast<size_t>(sz));
        out.push_back({raw_syms[i].name, start, sz, dig});
    }
    return true;
}

static bool load_slice_table(const std::string& path, std::map<std::string, std::string>& tbl, std::string& err) {
    std::ifstream ifs(path);
    if (!ifs) { err = "Cannot open table: " + path; return false; }
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::istringstream iss(line);
        std::string name, start_s, size_s, sha;
        if (!(iss >> name >> start_s >> size_s >> sha)) {
            err = "Malformed table line in " + path;
            return false;
        }
        tbl[name] = sha;
    }
    return true;
}

static std::string classify_seq(const std::vector<std::string>& seq) {
    size_t M = seq.size();
    bool all_same = true;
    for (size_t i = 1; i < M; i++) {
        if (seq[i] != seq[0]) { all_same = false; break; }
    }
    if (all_same) return "FIXED_AT_GEN2";

    for (size_t idx = 1; idx + 1 < M; idx++) {
        bool tail_same = true;
        for (size_t t = idx + 1; t < M; t++) {
            if (seq[t] != seq[idx]) { tail_same = false; break; }
        }
        if (tail_same) {
            return "DELAYED_FIXED_AT_GEN" + std::to_string(idx + 2);
        }
    }

    for (size_t idx = 0; idx + 2 < M; idx++) {
        for (size_t p = 2; idx + p < M; p++) {
            bool periodic = true;
            for (size_t t = idx; t + p < M; t++) {
                if (seq[t] != seq[t + p]) { periodic = false; break; }
            }
            if (periodic) {
                return "PERIODIC_P" + std::to_string(p) + "_AT_GEN" + std::to_string(idx + 2);
            }
        }
    }
    return "UNSTABILIZED_THROUGH_GEN" + std::to_string(M + 1);
}

static std::string classify_table_seq(const std::vector<std::map<std::string, std::string>>& tables) {
    size_t M = tables.size();
    auto eq_tbl = [&](size_t a, size_t b) { return tables[a] == tables[b]; };

    bool all_same = true;
    for (size_t i = 1; i < M; i++) {
        if (!eq_tbl(i, 0)) { all_same = false; break; }
    }
    if (all_same) return "FIXED_AT_GEN2";

    for (size_t idx = 1; idx + 1 < M; idx++) {
        bool tail_same = true;
        for (size_t t = idx + 1; t < M; t++) {
            if (!eq_tbl(t, idx)) { tail_same = false; break; }
        }
        if (tail_same) {
            return "DELAYED_FIXED_AT_GEN" + std::to_string(idx + 2);
        }
    }

    for (size_t idx = 0; idx + 2 < M; idx++) {
        for (size_t p = 2; idx + p < M; p++) {
            bool periodic = true;
            for (size_t t = idx; t + p < M; t++) {
                if (!eq_tbl(t, t + p)) { periodic = false; break; }
            }
            if (periodic) {
                return "PERIODIC_P" + std::to_string(p) + "_AT_GEN" + std::to_string(idx + 2);
            }
        }
    }
    return "UNSTABILIZED_THROUGH_GEN" + std::to_string(M + 1);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: orbit_slice [slice|audit] <elf> <map> | diff <a.tbl> <b.tbl> | classify <gen2.tbl> <gen3.tbl> ...\n";
        return 2;
    }

    std::string cmd = argv[1];
    std::string err;

    if (cmd == "audit") {
        if (argc != 4) { std::cerr << "usage: orbit_slice audit <elf> <map>\n"; return 2; }
        ElfTextInfo info;
        uint64_t fn_region_end = 0;
        std::vector<SymEntry> raw_syms;
        std::vector<SlicedFn> fns;
        if (!slice_binary(argv[2], argv[3], info, fn_region_end, raw_syms, fns, err)) {
            std::cerr << "error: " << err << "\n";
            return 1;
        }
        uint64_t bss_zero = raw_syms.size() - fns.size();
        uint64_t covered = 0;
        uint64_t inter_gaps = 0;
        uint64_t overlaps = 0;
        for (size_t i = 0; i < fns.size(); i++) {
            covered += fns[i].size;
            if (i > 0) {
                uint64_t prev_end = fns[i - 1].start + fns[i - 1].size;
                if (fns[i].start < prev_end) overlaps++;
                else inter_gaps += (fns[i].start - prev_end);
            }
        }
        uint64_t leading_gap = fns.empty() ? (fn_region_end - info.text_vaddr) : (fns.front().start - info.text_vaddr);
        uint64_t trailing_gap = fns.empty() ? 0 : (fn_region_end - (fns.back().start + fns.back().size));
        uint64_t trampoline_bytes = info.text_end - fn_region_end;
        int p0 = (overlaps == 0 && leading_gap == 0 && trailing_gap == 0 && inter_gaps == 0) ? 1 : 0;
        std::cout << "text_vaddr=" << hex_u64(info.text_vaddr) << "\n"
                  << "e_entry=" << hex_u64(info.e_entry) << "\n"
                  << "text_end=" << hex_u64(info.text_end) << "\n"
                  << "fn_region_end=" << hex_u64(fn_region_end) << "\n"
                  << "map_entries=" << raw_syms.size() << "\n"
                  << "bss_zero_size_entries=" << bss_zero << "\n"
                  << "function_entries=" << fns.size() << "\n"
                  << "covered_function_bytes=" << covered << "\n"
                  << "inter_function_gap_bytes=" << inter_gaps << "\n"
                  << "leading_gap_bytes=" << leading_gap << "\n"
                  << "trailing_gap_bytes=" << trailing_gap << "\n"
                  << "overlap_count=" << overlaps << "\n"
                  << "unmapped_entry_trampoline_bytes=" << trampoline_bytes << "\n"
                  << "p0_tiles_fn_region=" << p0 << "\n";
        return 0;
    }

    if (cmd == "diff") {
        if (argc != 4) { std::cerr << "usage: orbit_slice diff <a.tbl> <b.tbl>\n"; return 2; }
        std::map<std::string, std::string> a, b;
        if (!load_slice_table(argv[2], a, err) || !load_slice_table(argv[3], b, err)) {
            std::cerr << "error: " << err << "\n";
            return 1;
        }
        std::vector<std::string> names;
        for (const auto& kv : a) names.push_back(kv.first);
        for (const auto& kv : b) if (a.find(kv.first) == a.end()) names.push_back(kv.first);
        std::sort(names.begin(), names.end());
        struct DiffRow { std::string tag, name, ha, hb; };
        std::vector<DiffRow> diffs;
        for (const auto& nm : names) {
            auto ita = a.find(nm);
            auto itb = b.find(nm);
            if (ita == a.end()) diffs.push_back({"ADDED", nm, "-", itb->second});
            else if (itb == b.end()) diffs.push_back({"REMOVED", nm, ita->second, "-"});
            else if (ita->second != itb->second) diffs.push_back({"CHANGED", nm, ita->second, itb->second});
        }
        std::cout << "fnchanged " << diffs.size() << "\n";
        for (const auto& d : diffs) {
            std::cout << d.tag << " " << d.name << " " << d.ha << " " << d.hb << "\n";
        }
        return 0;
    }

    if (cmd == "classify") {
        if (argc < 4) { std::cerr << "usage: orbit_slice classify <gen2.tbl> <gen3.tbl> ...\n"; return 2; }
        size_t M = static_cast<size_t>(argc - 2);
        std::vector<std::map<std::string, std::string>> tables(M);
        for (size_t i = 0; i < M; i++) {
            if (!load_slice_table(argv[2 + i], tables[i], err)) {
                std::cerr << "error: " << err << "\n";
                return 1;
            }
        }
        std::cout << "generations " << M << "\n";
        std::map<std::string, int> all_names_map;
        for (const auto& t : tables) {
            for (const auto& kv : t) all_names_map[kv.first] = 1;
        }
        for (size_t g = 1; g < M; g++) {
            size_t chg = 0;
            for (const auto& kv : all_names_map) {
                auto it_prev = tables[g - 1].find(kv.first);
                auto it_cur = tables[g].find(kv.first);
                std::string hp = (it_prev == tables[g - 1].end()) ? "-" : it_prev->second;
                std::string hc = (it_cur == tables[g].end()) ? "-" : it_cur->second;
                if (hp != hc) chg++;
            }
            std::cout << "fnchanged_gen" << (g + 2) << " " << chg << "\n";
        }
        std::cout << "binary_table_orbit " << classify_table_seq(tables) << "\n";
        size_t cnt_fixed2 = 0, cnt_delayed = 0, cnt_periodic = 0, cnt_unstab = 0;
        std::vector<std::pair<std::string, std::string>> per_fn;
        per_fn.reserve(all_names_map.size());
        for (const auto& kv : all_names_map) {
            std::vector<std::string> seq(M);
            for (size_t g = 0; g < M; g++) {
                auto it = tables[g].find(kv.first);
                seq[g] = (it == tables[g].end()) ? "-" : it->second;
            }
            std::string cls = classify_seq(seq);
            if (cls == "FIXED_AT_GEN2") cnt_fixed2++;
            else if (cls.rfind("DELAYED_FIXED_", 0) == 0) cnt_delayed++;
            else if (cls.rfind("PERIODIC_", 0) == 0) cnt_periodic++;
            else cnt_unstab++;
            per_fn.push_back({kv.first, cls});
        }
        std::cout << "total_functions " << per_fn.size() << "\n"
                  << "count_FIXED_AT_GEN2 " << cnt_fixed2 << "\n"
                  << "count_DELAYED_FIXED " << cnt_delayed << "\n"
                  << "count_PERIODIC " << cnt_periodic << "\n"
                  << "count_UNSTABILIZED " << cnt_unstab << "\n";
        for (const auto& p : per_fn) {
            std::cout << p.first << " " << p.second << "\n";
        }
        return 0;
    }

    std::string elf_path, map_path;
    if (cmd == "slice") {
        if (argc != 4) { std::cerr << "usage: orbit_slice slice <elf> <map>\n"; return 2; }
        elf_path = argv[2];
        map_path = argv[3];
    } else {
        if (argc != 3) { std::cerr << "usage: orbit_slice [slice] <elf> <map>\n"; return 2; }
        elf_path = argv[1];
        map_path = argv[2];
    }

    ElfTextInfo info;
    uint64_t fn_region_end = 0;
    std::vector<SymEntry> raw_syms;
    std::vector<SlicedFn> fns;
    if (!slice_binary(elf_path, map_path, info, fn_region_end, raw_syms, fns, err)) {
        std::cerr << "error: " << err << "\n";
        return 1;
    }
    for (const auto& f : fns) {
        std::cout << f.name << " " << hex_u64(f.start) << " " << f.size << " " << f.sha256 << "\n";
    }
    return 0;
}
__ORBIT_END_SLICE_CPP__
[[ "$(sha "$WORK/orbit_slice.cpp")" == "$SLICE_CPP_SHA" ]] || die slice_cpp_sha_mismatch
cat <<'__ORBIT_END_SLICE_SIO__' > "$WORK/orbit_slice.sio"
// orbit_slice.sio — Sounio implementation of ELF per-function slicer and orbit classifier.
// Mirrors orbit_slice.cpp byte-for-byte across modes:
//   orbit_slice [slice] <elf> <map>
//   orbit_slice audit <elf> <map>
//   orbit_slice diff <a.tbl> <b.tbl>
//   orbit_slice classify <gen2.tbl> <gen3.tbl> ...

var G_SHA_K: [i64; 64] = [0; 64]
var G_SHA_H: [i64; 8] = [0; 8]
var G_SHA_W: [i64; 64] = [0; 64]
var G_SHA_TAIL: [i64; 128] = [0; 128]
var G_SHA_DIG: [i64; 8] = [0; 8]

var G_SYM_VADDR: [i64; 32768] = [0; 32768]
var G_SYM_ORIG: [i64; 32768] = [0; 32768]
var G_SYM_NAME_OFF: [i64; 32768] = [0; 32768]
var G_SYM_NAME_LEN: [i64; 32768] = [0; 32768]
var G_SYM_IDX: [i64; 32768] = [0; 32768]
var G_SYM_TMP: [i64; 32768] = [0; 32768]

var G_FN_START: [i64; 32768] = [0; 32768]
var G_FN_SIZE: [i64; 32768] = [0; 32768]
var G_FN_ORIG: [i64; 32768] = [0; 32768]

// Pools and table structures for diff and classify (up to 32768 unique fns x 8 gens)
var G_NAME_POOL: [i8; 4194304] = [0; 4194304]
var G_NAME_POOL_USED: i64 = 0

var G_HASH_POOL: [i8; 16777216] = [0; 16777216]
var G_HASH_POOL_USED: i64 = 0

// Open-addressing hash table storing (uniq_id + 1), where 0 means empty
var G_HT_IDX: [i64; 131072] = [0; 131072]

var G_UNIQ_COUNT: i64 = 0
var G_UNIQ_NAME_OFF: [i64; 32768] = [0; 32768]
var G_UNIQ_NAME_LEN: [i64; 32768] = [0; 32768]
var G_UNIQ_SORT: [i64; 32768] = [0; 32768]
var G_UNIQ_TMP: [i64; 32768] = [0; 32768]

// Per (gen, uniq_id) cell hash offsets; G_CELL_PRESENT=0 means absent ("-")
var G_CELL_PRESENT: [i64; 262144] = [0; 262144]
var G_CELL_HASH_OFF: [i64; 262144] = [0; 262144]
var G_CELL_HASH_LEN: [i64; 262144] = [0; 262144]

// Class encoding for classify output:
//   kind: 0=FIXED_AT_GEN2, 1=DELAYED_FIXED, 2=PERIODIC, 3=UNSTABILIZED
var G_FN_CLS_KIND: [i64; 32768] = [0; 32768]
var G_FN_CLS_ARG1: [i64; 32768] = [0; 32768]
var G_FN_CLS_ARG2: [i64; 32768] = [0; 32768]

fn u32(x: i64) -> i64 {
    x & 4294967295
}

fn rotr32(x: i64, n: i64) -> i64 {
    let ux = u32(x)
    u32((ux >> n) | (ux << (32 - n)))
}

fn sha256_init_k() with Mut {
    G_SHA_K[0] = 1116352408
    G_SHA_K[1] = 1899447441
    G_SHA_K[2] = 3049323471
    G_SHA_K[3] = 3921009573
    G_SHA_K[4] = 961987163
    G_SHA_K[5] = 1508970993
    G_SHA_K[6] = 2453635748
    G_SHA_K[7] = 2870763221
    G_SHA_K[8] = 3624381080
    G_SHA_K[9] = 310598401
    G_SHA_K[10] = 607225278
    G_SHA_K[11] = 1426881987
    G_SHA_K[12] = 1925078388
    G_SHA_K[13] = 2162078206
    G_SHA_K[14] = 2614888103
    G_SHA_K[15] = 3248222580
    G_SHA_K[16] = 3835390401
    G_SHA_K[17] = 4022224774
    G_SHA_K[18] = 264347078
    G_SHA_K[19] = 604807628
    G_SHA_K[20] = 770255983
    G_SHA_K[21] = 1249150122
    G_SHA_K[22] = 1555081692
    G_SHA_K[23] = 1996064986
    G_SHA_K[24] = 2554220882
    G_SHA_K[25] = 2821834349
    G_SHA_K[26] = 2952996808
    G_SHA_K[27] = 3210313671
    G_SHA_K[28] = 3336571891
    G_SHA_K[29] = 3584528711
    G_SHA_K[30] = 113926993
    G_SHA_K[31] = 338241895
    G_SHA_K[32] = 666307205
    G_SHA_K[33] = 773529912
    G_SHA_K[34] = 1294757372
    G_SHA_K[35] = 1396182291
    G_SHA_K[36] = 1695183700
    G_SHA_K[37] = 1986661051
    G_SHA_K[38] = 2177026350
    G_SHA_K[39] = 2456956037
    G_SHA_K[40] = 2730485921
    G_SHA_K[41] = 2820302411
    G_SHA_K[42] = 3259730800
    G_SHA_K[43] = 3345764771
    G_SHA_K[44] = 3516065817
    G_SHA_K[45] = 3600352804
    G_SHA_K[46] = 4094571909
    G_SHA_K[47] = 275423344
    G_SHA_K[48] = 430227734
    G_SHA_K[49] = 506948616
    G_SHA_K[50] = 659060556
    G_SHA_K[51] = 883997877
    G_SHA_K[52] = 958139571
    G_SHA_K[53] = 1322822218
    G_SHA_K[54] = 1537002063
    G_SHA_K[55] = 1747873779
    G_SHA_K[56] = 1955562222
    G_SHA_K[57] = 2024104815
    G_SHA_K[58] = 2227730452
    G_SHA_K[59] = 2361852424
    G_SHA_K[60] = 2428436474
    G_SHA_K[61] = 2756734187
    G_SHA_K[62] = 3204031479
    G_SHA_K[63] = 3329325298
}

fn sha256_compress_w() with Mut {
    var t: i64 = 16
    while t < 64 {
        let w15 = G_SHA_W[(t - 15) as usize]
        let w2 = G_SHA_W[(t - 2) as usize]
        let s0 = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3)
        let s1 = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >> 10)
        G_SHA_W[t as usize] = u32(G_SHA_W[(t - 16) as usize] + s0 + G_SHA_W[(t - 7) as usize] + s1)
        t = t + 1
    }

    var a = G_SHA_H[0]
    var b = G_SHA_H[1]
    var c = G_SHA_H[2]
    var d = G_SHA_H[3]
    var e = G_SHA_H[4]
    var f = G_SHA_H[5]
    var g = G_SHA_H[6]
    var hh = G_SHA_H[7]

    t = 0
    while t < 64 {
        let S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25)
        let ch = (e & f) ^ (u32(~e) & g)
        let temp1 = u32(hh + S1 + ch + G_SHA_K[t as usize] + G_SHA_W[t as usize])
        let S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22)
        let maj = (a & b) ^ (a & c) ^ (b & c)
        let temp2 = u32(S0 + maj)
        hh = g
        g = f
        f = e
        e = u32(d + temp1)
        d = c
        c = b
        b = a
        a = u32(temp1 + temp2)
        t = t + 1
    }

    G_SHA_H[0] = u32(G_SHA_H[0] + a)
    G_SHA_H[1] = u32(G_SHA_H[1] + b)
    G_SHA_H[2] = u32(G_SHA_H[2] + c)
    G_SHA_H[3] = u32(G_SHA_H[3] + d)
    G_SHA_H[4] = u32(G_SHA_H[4] + e)
    G_SHA_H[5] = u32(G_SHA_H[5] + f)
    G_SHA_H[6] = u32(G_SHA_H[6] + g)
    G_SHA_H[7] = u32(G_SHA_H[7] + hh)
}

fn sha256_slice(data: string, start_off: i64, len: i64) with Mut, Div {
    G_SHA_H[0] = 1779033703
    G_SHA_H[1] = 3144134277
    G_SHA_H[2] = 1013904242
    G_SHA_H[3] = 2773480762
    G_SHA_H[4] = 1359893119
    G_SHA_H[5] = 2600822924
    G_SHA_H[6] = 528734635
    G_SHA_H[7] = 1541459225

    let full_blocks = len / 64
    var blk: i64 = 0
    while blk < full_blocks {
        let base = start_off + blk * 64
        var t: i64 = 0
        while t < 16 {
            let b0 = str_char_at(data, base + t * 4)
            let b1 = str_char_at(data, base + t * 4 + 1)
            let b2 = str_char_at(data, base + t * 4 + 2)
            let b3 = str_char_at(data, base + t * 4 + 3)
            G_SHA_W[t as usize] = (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
            t = t + 1
        }
        sha256_compress_w()
        blk = blk + 1
    }

    let rem = len - full_blocks * 64
    var i: i64 = 0
    while i < 128 {
        G_SHA_TAIL[i as usize] = 0
        i = i + 1
    }
    let tail_src = start_off + full_blocks * 64
    i = 0
    while i < rem {
        G_SHA_TAIL[i as usize] = str_char_at(data, tail_src + i)
        i = i + 1
    }
    G_SHA_TAIL[rem as usize] = 128

    var total_tail: i64 = 128
    if rem + 1 + 8 <= 64 {
        total_tail = 64
    }
    let bit_len = len * 8
    var bi: i64 = 0
    while bi < 8 {
        G_SHA_TAIL[(total_tail - 1 - bi) as usize] = (bit_len >> (bi * 8)) & 255
        bi = bi + 1
    }

    var t: i64 = 0
    while t < 16 {
        G_SHA_W[t as usize] = (G_SHA_TAIL[(t * 4) as usize] << 24) | (G_SHA_TAIL[(t * 4 + 1) as usize] << 16) | (G_SHA_TAIL[(t * 4 + 2) as usize] << 8) | G_SHA_TAIL[(t * 4 + 3) as usize]
        t = t + 1
    }
    sha256_compress_w()

    if total_tail == 128 {
        t = 0
        while t < 16 {
            let off = 64 + t * 4
            G_SHA_W[t as usize] = (G_SHA_TAIL[off as usize] << 24) | (G_SHA_TAIL[(off + 1) as usize] << 16) | (G_SHA_TAIL[(off + 2) as usize] << 8) | G_SHA_TAIL[(off + 3) as usize]
            t = t + 1
        }
        sha256_compress_w()
    }

    i = 0
    while i < 8 {
        G_SHA_DIG[i as usize] = G_SHA_H[i as usize]
        i = i + 1
    }
}

fn print_hex_nibble(n: i64) with IO {
    let d = n & 15
    if d < 10 {
        print_char(48 + d)
    } else {
        print_char(87 + d)
    }
}

fn print_sha_dig() with IO {
    var i: i64 = 0
    while i < 8 {
        let w = G_SHA_DIG[i as usize]
        var nib: i64 = 0
        while nib < 8 {
            let sh = (7 - nib) * 4
            print_hex_nibble((w >> sh) & 15)
            nib = nib + 1
        }
        i = i + 1
    }
}

fn print_hex_u64(val: i64) with IO, Mut {
    print("0x")
    if val == 0 {
        print_char(48)
        return
    }
    var buf: [i64; 16] = [0; 16]
    var n: i64 = 0
    var v = val
    var nib: i64 = 0
    // Support unsigned 64-bit values cleanly
    while nib < 16 {
        let d = (v >> (nib * 4)) & 15
        buf[nib as usize] = d
        if d != 0 {
            n = nib + 1
        }
        nib = nib + 1
    }
    var k = n - 1
    while k >= 0 {
        print_hex_nibble(buf[k as usize])
        k = k - 1
    }
}

fn rd16(b: string, off: i64) -> i64 {
    str_char_at(b, off) | (str_char_at(b, off + 1) << 8)
}

fn rd32(b: string, off: i64) -> i64 {
    str_char_at(b, off) | (str_char_at(b, off + 1) << 8) | (str_char_at(b, off + 2) << 16) | (str_char_at(b, off + 3) << 24)
}

fn rd64(b: string, off: i64) -> i64 {
    var v: i64 = 0
    var i: i64 = 0
    while i < 8 {
        v = v | (str_char_at(b, off + i) << (i * 8))
        i = i + 1
    }
    v
}

// Parse hex string slice [p, q) into signed i64 (unsigned 64-bit pattern).
// Returns (ok: 1 or 0) via global G_HEX_OK and G_HEX_VAL.
var G_HEX_OK: i64 = 0
var G_HEX_VAL: i64 = 0

fn parse_hex_slice(s: string, p_in: i64, q: i64) with Mut {
    var i = p_in
    if q - i >= 2 {
        let c0 = str_char_at(s, i)
        let c1 = str_char_at(s, i + 1)
        if c0 == 48 && (c1 == 120 || c1 == 88) {
            i = i + 2
        }
    }
    if i >= q {
        G_HEX_OK = 0
        return
    }
    var v: i64 = 0
    while i < q {
        let c = str_char_at(s, i)
        var d: i64 = -1
        if c >= 48 && c <= 57 {
            d = c - 48
        } else if c >= 97 && c <= 102 {
            d = c - 97 + 10
        } else if c >= 65 && c <= 70 {
            d = c - 65 + 10
        }
        if d < 0 {
            G_HEX_OK = 0
            return
        }
        v = (v << 4) | d
        i = i + 1
    }
    G_HEX_VAL = v
    G_HEX_OK = 1
}

fn str_lit_eq(a: string, b: string) -> bool {
    let la = str_len(a)
    let lb = str_len(b)
    if la != lb {
        return false
    }
    var i: i64 = 0
    while i < la {
        if str_char_at(a, i) != str_char_at(b, i) {
            return false
        }
        i = i + 1
    }
    true
}

fn sym_less(ia: i64, ib: i64) -> bool {
    let va = G_SYM_VADDR[ia as usize]
    let vb = G_SYM_VADDR[ib as usize]
    if va != vb {
        return va < vb
    }
    G_SYM_ORIG[ia as usize] < G_SYM_ORIG[ib as usize]
}

fn sym_mergesort(l: i64, r: i64) with Mut, Div {
    if r - l <= 1 {
        return
    }
    let mid = l + (r - l) / 2
    sym_mergesort(l, mid)
    sym_mergesort(mid, r)
    var i = l
    var j = mid
    var k = l
    while i < mid && j < r {
        if sym_less(G_SYM_IDX[i as usize], G_SYM_IDX[j as usize]) {
            G_SYM_TMP[k as usize] = G_SYM_IDX[i as usize]
            i = i + 1
        } else {
            G_SYM_TMP[k as usize] = G_SYM_IDX[j as usize]
            j = j + 1
        }
        k = k + 1
    }
    while i < mid {
        G_SYM_TMP[k as usize] = G_SYM_IDX[i as usize]
        i = i + 1
        k = k + 1
    }
    while j < r {
        G_SYM_TMP[k as usize] = G_SYM_IDX[j as usize]
        j = j + 1
        k = k + 1
    }
    k = l
    while k < r {
        G_SYM_IDX[k as usize] = G_SYM_TMP[k as usize]
        k = k + 1
    }
}

var G_ELF_ENTRY: i64 = 0
var G_TEXT_VADDR: i64 = 0
var G_TEXT_FOFF: i64 = 0
var G_TEXT_FILESZ: i64 = 0
var G_TEXT_END: i64 = 0
var G_FN_REGION_END: i64 = 0
var G_RAW_SYMS: i64 = 0
var G_FN_COUNT: i64 = 0

fn parse_elf_hdr(elf: string, elf_sz: i64) -> i64 with Mut, IO {
    if elf_sz < 64 {
        print("error: ELF too small\n")
        return 1
    }
    if str_char_at(elf, 0) != 127 || str_char_at(elf, 1) != 69 || str_char_at(elf, 2) != 76 || str_char_at(elf, 3) != 70 {
        print("error: Bad ELF magic\n")
        return 1
    }
    if str_char_at(elf, 4) != 2 || str_char_at(elf, 5) != 1 {
        print("error: Not ELF64 little-endian\n")
        return 1
    }
    G_ELF_ENTRY = rd64(elf, 24)
    let e_phoff = rd64(elf, 32)
    let e_phentsize = rd16(elf, 54)
    let e_phnum = rd16(elf, 56)
    if e_phentsize != 56 {
        print("error: Unexpected e_phentsize\n")
        return 1
    }
    if e_phoff + e_phnum * 56 > elf_sz {
        print("error: Program headers out of range\n")
        return 1
    }

    var found: i64 = 0
    var i: i64 = 0
    while i < e_phnum {
        let ph = e_phoff + i * 56
        let p_type = rd32(elf, ph)
        let p_flags = rd32(elf, ph + 4)
        if p_type == 1 && (p_flags & 1) != 0 {
            G_TEXT_FOFF = rd64(elf, ph + 8)
            G_TEXT_VADDR = rd64(elf, ph + 16)
            G_TEXT_FILESZ = rd64(elf, ph + 32)
            G_TEXT_END = G_TEXT_VADDR + G_TEXT_FILESZ
            found = 1
            i = e_phnum
        } else {
            i = i + 1
        }
    }
    if found == 0 {
        print("error: No executable PT_LOAD segment\n")
        return 1
    }
    if G_TEXT_FOFF + G_TEXT_FILESZ > elf_sz {
        print("error: Text segment exceeds file\n")
        return 1
    }
    0
}

fn parse_map_buf(mbuf: string, msz: i64) -> i64 with Mut, IO, Div {
    G_RAW_SYMS = 0
    var pos: i64 = 0
    while pos < msz {
        var line_end = pos
        while line_end < msz && str_char_at(mbuf, line_end) != 10 {
            line_end = line_end + 1
        }
        var clean_end = line_end
        if clean_end > pos && str_char_at(mbuf, clean_end - 1) == 13 {
            clean_end = clean_end - 1
        }
        var p = pos
        while p < clean_end && (str_char_at(mbuf, p) == 32 || str_char_at(mbuf, p) == 9) {
            p = p + 1
        }
        if p < clean_end {
            var q = p
            while q < clean_end && str_char_at(mbuf, q) != 32 && str_char_at(mbuf, q) != 9 {
                q = q + 1
            }
            parse_hex_slice(mbuf, p, q)
            if G_HEX_OK == 0 {
                print("error: Bad hex vaddr in map\n")
                return 1
            }
            while q < clean_end && (str_char_at(mbuf, q) == 32 || str_char_at(mbuf, q) == 9) {
                q = q + 1
            }
            var r = clean_end
            while r > q && (str_char_at(mbuf, r - 1) == 32 || str_char_at(mbuf, r - 1) == 9) {
                r = r - 1
            }
            if q < r {
                if G_RAW_SYMS >= 32768 {
                    print("error: Symbol count exceeds capacity\n")
                    return 1
                }
                let id = G_RAW_SYMS
                G_SYM_VADDR[id as usize] = G_HEX_VAL
                G_SYM_ORIG[id as usize] = id
                G_SYM_NAME_OFF[id as usize] = q
                G_SYM_NAME_LEN[id as usize] = r - q
                G_SYM_IDX[id as usize] = id
                G_RAW_SYMS = G_RAW_SYMS + 1
            }
        }
        pos = line_end + 1
    }
    if G_RAW_SYMS > 1 {
        sym_mergesort(0, G_RAW_SYMS)
    }
    0
}

fn build_sliced_ranges() -> i64 with Mut, IO {
    G_FN_REGION_END = G_TEXT_END
    if G_RAW_SYMS > 0 {
        let last_id = G_SYM_IDX[(G_RAW_SYMS - 1) as usize]
        let last_v = G_SYM_VADDR[last_id as usize]
        if G_ELF_ENTRY >= last_v && G_ELF_ENTRY <= G_TEXT_END {
            G_FN_REGION_END = G_ELF_ENTRY
        }
    }

    G_FN_COUNT = 0
    var i: i64 = 0
    while i < G_RAW_SYMS {
        let id = G_SYM_IDX[i as usize]
        let start = G_SYM_VADDR[id as usize]
        var next_start = G_FN_REGION_END
        if i + 1 < G_RAW_SYMS {
            let nid = G_SYM_IDX[(i + 1) as usize]
            next_start = G_SYM_VADDR[nid as usize]
        }
        if start < G_TEXT_VADDR || next_start > G_TEXT_END || next_start < start {
            print("error: Symbol range out of text segment\n")
            return 1
        }
        let sz = next_start - start
        if sz > 0 {
            let fi = G_FN_COUNT
            G_FN_START[fi as usize] = start
            G_FN_SIZE[fi as usize] = sz
            G_FN_ORIG[fi as usize] = id
            G_FN_COUNT = G_FN_COUNT + 1
        }
        i = i + 1
    }
    0
}

fn print_str_slice(s: string, off: i64, n: i64) with IO {
    var i: i64 = 0
    while i < n {
        print_char(str_char_at(s, off + i))
        i = i + 1
    }
}

fn run_slice(elf_path: string, map_path: string) -> i64 with Mut, IO, Div {
    let elf_sz = file_size(elf_path)
    if elf_sz < 0 {
        print("error: Cannot read ELF\n")
        return 1
    }
    let elf = read_file(elf_path)
    if parse_elf_hdr(elf, elf_sz) != 0 {
        return 1
    }
    let map_sz = file_size(map_path)
    if map_sz < 0 {
        print("error: Cannot open map file\n")
        return 1
    }
    let mbuf = read_file(map_path)
    if parse_map_buf(mbuf, map_sz) != 0 {
        return 1
    }
    if build_sliced_ranges() != 0 {
        return 1
    }

    var fi: i64 = 0
    while fi < G_FN_COUNT {
        let orig = G_FN_ORIG[fi as usize]
        let start = G_FN_START[fi as usize]
        let sz = G_FN_SIZE[fi as usize]
        let foff = G_TEXT_FOFF + (start - G_TEXT_VADDR)
        sha256_slice(elf, foff, sz)
        print_str_slice(mbuf, G_SYM_NAME_OFF[orig as usize], G_SYM_NAME_LEN[orig as usize])
        print(" ")
        print_hex_u64(start)
        print(" ")
        print_int(sz)
        print(" ")
        print_sha_dig()
        print("\n")
        fi = fi + 1
    }
    0
}

fn run_audit(elf_path: string, map_path: string) -> i64 with Mut, IO, Div {
    let elf_sz = file_size(elf_path)
    if elf_sz < 0 {
        print("error: Cannot read ELF\n")
        return 1
    }
    let elf = read_file(elf_path)
    if parse_elf_hdr(elf, elf_sz) != 0 {
        return 1
    }
    let map_sz = file_size(map_path)
    if map_sz < 0 {
        print("error: Cannot open map file\n")
        return 1
    }
    let mbuf = read_file(map_path)
    if parse_map_buf(mbuf, map_sz) != 0 {
        return 1
    }
    if build_sliced_ranges() != 0 {
        return 1
    }

    let bss_zero = G_RAW_SYMS - G_FN_COUNT
    var covered: i64 = 0
    var inter_gaps: i64 = 0
    var overlaps: i64 = 0
    var i: i64 = 0
    while i < G_FN_COUNT {
        covered = covered + G_FN_SIZE[i as usize]
        if i > 0 {
            let prev_end = G_FN_START[(i - 1) as usize] + G_FN_SIZE[(i - 1) as usize]
            let cur_start = G_FN_START[i as usize]
            if cur_start < prev_end {
                overlaps = overlaps + 1
            } else {
                inter_gaps = inter_gaps + (cur_start - prev_end)
            }
        }
        i = i + 1
    }

    var leading_gap: i64 = G_FN_REGION_END - G_TEXT_VADDR
    var trailing_gap: i64 = 0
    if G_FN_COUNT > 0 {
        leading_gap = G_FN_START[0] - G_TEXT_VADDR
        let last_end = G_FN_START[(G_FN_COUNT - 1) as usize] + G_FN_SIZE[(G_FN_COUNT - 1) as usize]
        trailing_gap = G_FN_REGION_END - last_end
    }
    let trampoline_bytes = G_TEXT_END - G_FN_REGION_END
    var p0: i64 = 0
    if overlaps == 0 && leading_gap == 0 && trailing_gap == 0 && inter_gaps == 0 {
        p0 = 1
    }

    print("text_vaddr=")
    print_hex_u64(G_TEXT_VADDR)
    print("\n")
    print("e_entry=")
    print_hex_u64(G_ELF_ENTRY)
    print("\n")
    print("text_end=")
    print_hex_u64(G_TEXT_END)
    print("\n")
    print("fn_region_end=")
    print_hex_u64(G_FN_REGION_END)
    print("\n")
    print("map_entries=")
    print_int(G_RAW_SYMS)
    print("\n")
    print("bss_zero_size_entries=")
    print_int(bss_zero)
    print("\n")
    print("function_entries=")
    print_int(G_FN_COUNT)
    print("\n")
    print("covered_function_bytes=")
    print_int(covered)
    print("\n")
    print("inter_function_gap_bytes=")
    print_int(inter_gaps)
    print("\n")
    print("leading_gap_bytes=")
    print_int(leading_gap)
    print("\n")
    print("trailing_gap_bytes=")
    print_int(trailing_gap)
    print("\n")
    print("overlap_count=")
    print_int(overlaps)
    print("\n")
    print("unmapped_entry_trampoline_bytes=")
    print_int(trampoline_bytes)
    print("\n")
    print("p0_tiles_fn_region=")
    print_int(p0)
    print("\n")
    0
}

fn hash_bytes_fnv(s: string, off: i64, n: i64) -> i64 {
    var h: i64 = 2166136261
    var i: i64 = 0
    while i < n {
        h = (h ^ str_char_at(s, off + i)) * 16777619
        h = h & 2147483647
        i = i + 1
    }
    h
}

fn name_eq_str(uid: i64, s: string, off: i64, n: i64) -> bool {
    if G_UNIQ_NAME_LEN[uid as usize] != n {
        return false
    }
    let base = G_UNIQ_NAME_OFF[uid as usize]
    var i: i64 = 0
    while i < n {
        let a = (G_NAME_POOL[(base + i) as usize] as i64) & 255
        let b = str_char_at(s, off + i)
        if a != b {
            return false
        }
        i = i + 1
    }
    true
}

fn intern_name(s: string, off: i64, n: i64) -> i64 with Mut, IO, Div {
    let h = hash_bytes_fnv(s, off, n)
    var slot = h & 131071
    while true {
        let entry = G_HT_IDX[slot as usize]
        if entry == 0 {
            if G_UNIQ_COUNT >= 32768 || G_NAME_POOL_USED + n > 4194304 {
                print("error: Name pool capacity exceeded\n")
                return -1
            }
            let uid = G_UNIQ_COUNT
            G_UNIQ_COUNT = G_UNIQ_COUNT + 1
            let noff = G_NAME_POOL_USED
            var i: i64 = 0
            while i < n {
                G_NAME_POOL[(noff + i) as usize] = (str_char_at(s, off + i) & 255) as i8
                i = i + 1
            }
            G_NAME_POOL_USED = G_NAME_POOL_USED + n
            G_UNIQ_NAME_OFF[uid as usize] = noff
            G_UNIQ_NAME_LEN[uid as usize] = n
            G_UNIQ_SORT[uid as usize] = uid
            G_HT_IDX[slot as usize] = uid + 1
            return uid
        }
        let uid = entry - 1
        if name_eq_str(uid, s, off, n) {
            return uid
        }
        slot = (slot + 1) & 131071
    }
    -1
}

fn store_cell_hash(gen_idx: i64, uid: i64, s: string, off: i64, n: i64) -> i64 with Mut, IO {
    if G_HASH_POOL_USED + n > 16777216 {
        print("error: Hash pool capacity exceeded\n")
        return 1
    }
    let hoff = G_HASH_POOL_USED
    var i: i64 = 0
    while i < n {
        G_HASH_POOL[(hoff + i) as usize] = (str_char_at(s, off + i) & 255) as i8
        i = i + 1
    }
    G_HASH_POOL_USED = G_HASH_POOL_USED + n
    let cell = gen_idx * 32768 + uid
    G_CELL_PRESENT[cell as usize] = 1
    G_CELL_HASH_OFF[cell as usize] = hoff
    G_CELL_HASH_LEN[cell as usize] = n
    0
}

fn load_table_into_gen(gen_idx: i64, path: string) -> i64 with Mut, IO, Div {
    let sz = file_size(path)
    if sz < 0 {
        print("error: Cannot open table: ")
        print(path)
        print("\n")
        return 1
    }
    let buf = read_file(path)
    var pos: i64 = 0
    while pos < sz {
        var line_end = pos
        while line_end < sz && str_char_at(buf, line_end) != 10 {
            line_end = line_end + 1
        }
        var clean_end = line_end
        if clean_end > pos && str_char_at(buf, clean_end - 1) == 13 {
            clean_end = clean_end - 1
        }
        // Skip empty / whitespace-only lines
        var p = pos
        while p < clean_end && (str_char_at(buf, p) == 32 || str_char_at(buf, p) == 9) {
            p = p + 1
        }
        if p < clean_end {
            // Token 1: name
            let n0 = p
            while p < clean_end && str_char_at(buf, p) != 32 && str_char_at(buf, p) != 9 { p = p + 1 }
            let n1 = p
            while p < clean_end && (str_char_at(buf, p) == 32 || str_char_at(buf, p) == 9) { p = p + 1 }
            // Token 2: start
            let s0 = p
            while p < clean_end && str_char_at(buf, p) != 32 && str_char_at(buf, p) != 9 { p = p + 1 }
            let s1 = p
            while p < clean_end && (str_char_at(buf, p) == 32 || str_char_at(buf, p) == 9) { p = p + 1 }
            // Token 3: size
            let z0 = p
            while p < clean_end && str_char_at(buf, p) != 32 && str_char_at(buf, p) != 9 { p = p + 1 }
            let z1 = p
            while p < clean_end && (str_char_at(buf, p) == 32 || str_char_at(buf, p) == 9) { p = p + 1 }
            // Token 4: sha
            let h0 = p
            while p < clean_end && str_char_at(buf, p) != 32 && str_char_at(buf, p) != 9 { p = p + 1 }
            let h1 = p

            if n1 <= n0 || s1 <= s0 || z1 <= z0 || h1 <= h0 {
                print("error: Malformed table line in ")
                print(path)
                print("\n")
                return 1
            }
            let uid = intern_name(buf, n0, n1 - n0)
            if uid < 0 {
                return 1
            }
            if store_cell_hash(gen_idx, uid, buf, h0, h1 - h0) != 0 {
                return 1
            }
        }
        pos = line_end + 1
    }
    0
}

fn uniq_name_less(ua: i64, ub: i64) -> bool {
    let la = G_UNIQ_NAME_LEN[ua as usize]
    let lb = G_UNIQ_NAME_LEN[ub as usize]
    let oa = G_UNIQ_NAME_OFF[ua as usize]
    let ob = G_UNIQ_NAME_OFF[ub as usize]
    var lim = la
    if lb < lim {
        lim = lb
    }
    var i: i64 = 0
    while i < lim {
        let ca = (G_NAME_POOL[(oa + i) as usize] as i64) & 255
        let cb = (G_NAME_POOL[(ob + i) as usize] as i64) & 255
        if ca != cb {
            return ca < cb
        }
        i = i + 1
    }
    la < lb
}

fn uniq_mergesort(l: i64, r: i64) with Mut, Div {
    if r - l <= 1 {
        return
    }
    let mid = l + (r - l) / 2
    uniq_mergesort(l, mid)
    uniq_mergesort(mid, r)
    var i = l
    var j = mid
    var k = l
    while i < mid && j < r {
        if uniq_name_less(G_UNIQ_SORT[i as usize], G_UNIQ_SORT[j as usize]) {
            G_UNIQ_TMP[k as usize] = G_UNIQ_SORT[i as usize]
            i = i + 1
        } else {
            G_UNIQ_TMP[k as usize] = G_UNIQ_SORT[j as usize]
            j = j + 1
        }
        k = k + 1
    }
    while i < mid {
        G_UNIQ_TMP[k as usize] = G_UNIQ_SORT[i as usize]
        i = i + 1
        k = k + 1
    }
    while j < r {
        G_UNIQ_TMP[k as usize] = G_UNIQ_SORT[j as usize]
        j = j + 1
        k = k + 1
    }
    k = l
    while k < r {
        G_UNIQ_SORT[k as usize] = G_UNIQ_TMP[k as usize]
        k = k + 1
    }
}

fn cell_hash_eq(ga: i64, gb: i64, uid: i64) -> bool {
    let ca = ga * 32768 + uid
    let cb = gb * 32768 + uid
    let pa = G_CELL_PRESENT[ca as usize]
    let pb = G_CELL_PRESENT[cb as usize]
    if pa != pb {
        return false
    }
    if pa == 0 {
        return true
    }
    let la = G_CELL_HASH_LEN[ca as usize]
    let lb = G_CELL_HASH_LEN[cb as usize]
    if la != lb {
        return false
    }
    let oa = G_CELL_HASH_OFF[ca as usize]
    let ob = G_CELL_HASH_OFF[cb as usize]
    var i: i64 = 0
    while i < la {
        if G_HASH_POOL[(oa + i) as usize] != G_HASH_POOL[(ob + i) as usize] {
            return false
        }
        i = i + 1
    }
    true
}

fn print_uniq_name(uid: i64) with IO {
    let off = G_UNIQ_NAME_OFF[uid as usize]
    let n = G_UNIQ_NAME_LEN[uid as usize]
    var i: i64 = 0
    while i < n {
        print_char((G_NAME_POOL[(off + i) as usize] as i64) & 255)
        i = i + 1
    }
}

fn print_cell_hash(g: i64, uid: i64) with IO {
    let c = g * 32768 + uid
    if G_CELL_PRESENT[c as usize] == 0 {
        print("-")
        return
    }
    let off = G_CELL_HASH_OFF[c as usize]
    let n = G_CELL_HASH_LEN[c as usize]
    var i: i64 = 0
    while i < n {
        print_char((G_HASH_POOL[(off + i) as usize] as i64) & 255)
        i = i + 1
    }
}

fn run_diff(path_a: string, path_b: string) -> i64 with Mut, IO, Div {
    if load_table_into_gen(0, path_a) != 0 {
        return 1
    }
    if load_table_into_gen(1, path_b) != 0 {
        return 1
    }
    if G_UNIQ_COUNT > 1 {
        uniq_mergesort(0, G_UNIQ_COUNT)
    }

    var diff_cnt: i64 = 0
    var i: i64 = 0
    while i < G_UNIQ_COUNT {
        let uid = G_UNIQ_SORT[i as usize]
        if !cell_hash_eq(0, 1, uid) {
            diff_cnt = diff_cnt + 1
        }
        i = i + 1
    }
    print("fnchanged ")
    print_int(diff_cnt)
    print("\n")

    i = 0
    while i < G_UNIQ_COUNT {
        let uid = G_UNIQ_SORT[i as usize]
        if !cell_hash_eq(0, 1, uid) {
            let pa = G_CELL_PRESENT[uid as usize]
            let pb = G_CELL_PRESENT[(32768 + uid) as usize]
            if pa == 0 {
                print("ADDED ")
            } else if pb == 0 {
                print("REMOVED ")
            } else {
                print("CHANGED ")
            }
            print_uniq_name(uid)
            print(" ")
            print_cell_hash(0, uid)
            print(" ")
            print_cell_hash(1, uid)
            print("\n")
        }
        i = i + 1
    }
    0
}

fn tables_equal(ga: i64, gb: i64) -> bool {
    var i: i64 = 0
    while i < G_UNIQ_COUNT {
        if !cell_hash_eq(ga, gb, i) {
            return false
        }
        i = i + 1
    }
    true
}

fn print_class(kind: i64, arg1: i64, arg2: i64) with IO {
    if kind == 0 {
        print("FIXED_AT_GEN2")
    } else if kind == 1 {
        print("DELAYED_FIXED_AT_GEN")
        print_int(arg1)
    } else if kind == 2 {
        print("PERIODIC_P")
        print_int(arg1)
        print("_AT_GEN")
        print_int(arg2)
    } else {
        print("UNSTABILIZED_THROUGH_GEN")
        print_int(arg1)
    }
}

var G_RES_KIND: i64 = 0
var G_RES_ARG1: i64 = 0
var G_RES_ARG2: i64 = 0

fn classify_table_sequence(m: i64) with Mut {
    var all_same: i64 = 1
    var i: i64 = 1
    while i < m {
        if !tables_equal(i, 0) {
            all_same = 0
            i = m
        } else {
            i = i + 1
        }
    }
    if all_same == 1 {
        G_RES_KIND = 0
        G_RES_ARG1 = 0
        G_RES_ARG2 = 0
        return
    }

    var idx: i64 = 1
    while idx + 1 < m {
        var tail_same: i64 = 1
        var t = idx + 1
        while t < m {
            if !tables_equal(t, idx) {
                tail_same = 0
                t = m
            } else {
                t = t + 1
            }
        }
        if tail_same == 1 {
            G_RES_KIND = 1
            G_RES_ARG1 = idx + 2
            G_RES_ARG2 = 0
            return
        }
        idx = idx + 1
    }

    idx = 0
    while idx + 2 < m {
        var p: i64 = 2
        while idx + p < m {
            var periodic: i64 = 1
            var t = idx
            while t + p < m {
                if !tables_equal(t, t + p) {
                    periodic = 0
                    t = m
                } else {
                    t = t + 1
                }
            }
            if periodic == 1 {
                G_RES_KIND = 2
                G_RES_ARG1 = p
                G_RES_ARG2 = idx + 2
                return
            }
            p = p + 1
        }
        idx = idx + 1
    }

    G_RES_KIND = 3
    G_RES_ARG1 = m + 1
    G_RES_ARG2 = 0
}

fn classify_fn_sequence(uid: i64, m: i64) with Mut {
    var all_same: i64 = 1
    var i: i64 = 1
    while i < m {
        if !cell_hash_eq(i, 0, uid) {
            all_same = 0
            i = m
        } else {
            i = i + 1
        }
    }
    if all_same == 1 {
        G_RES_KIND = 0
        G_RES_ARG1 = 0
        G_RES_ARG2 = 0
        return
    }

    var idx: i64 = 1
    while idx + 1 < m {
        var tail_same: i64 = 1
        var t = idx + 1
        while t < m {
            if !cell_hash_eq(t, idx, uid) {
                tail_same = 0
                t = m
            } else {
                t = t + 1
            }
        }
        if tail_same == 1 {
            G_RES_KIND = 1
            G_RES_ARG1 = idx + 2
            G_RES_ARG2 = 0
            return
        }
        idx = idx + 1
    }

    idx = 0
    while idx + 2 < m {
        var p: i64 = 2
        while idx + p < m {
            var periodic: i64 = 1
            var t = idx
            while t + p < m {
                if !cell_hash_eq(t, t + p, uid) {
                    periodic = 0
                    t = m
                } else {
                    t = t + 1
                }
            }
            if periodic == 1 {
                G_RES_KIND = 2
                G_RES_ARG1 = p
                G_RES_ARG2 = idx + 2
                return
            }
            p = p + 1
        }
        idx = idx + 1
    }

    G_RES_KIND = 3
    G_RES_ARG1 = m + 1
    G_RES_ARG2 = 0
}

fn run_classify(argc: i64) -> i64 with Mut, IO, Div {
    let m = argc - 1
    if m < 2 || m > 8 {
        print("error: classify expects 2..8 table paths\n")
        return 2
    }
    var g: i64 = 0
    while g < m {
        if load_table_into_gen(g, get_arg(1 + g)) != 0 {
            return 1
        }
        g = g + 1
    }
    if G_UNIQ_COUNT > 1 {
        uniq_mergesort(0, G_UNIQ_COUNT)
    }

    print("generations ")
    print_int(m)
    print("\n")

    g = 1
    while g < m {
        var chg: i64 = 0
        var i: i64 = 0
        while i < G_UNIQ_COUNT {
            if !cell_hash_eq(g - 1, g, i) {
                chg = chg + 1
            }
            i = i + 1
        }
        print("fnchanged_gen")
        print_int(g + 2)
        print(" ")
        print_int(chg)
        print("\n")
        g = g + 1
    }

    classify_table_sequence(m)
    print("binary_table_orbit ")
    print_class(G_RES_KIND, G_RES_ARG1, G_RES_ARG2)
    print("\n")

    var cnt0: i64 = 0
    var cnt1: i64 = 0
    var cnt2: i64 = 0
    var cnt3: i64 = 0
    var i: i64 = 0
    while i < G_UNIQ_COUNT {
        let uid = G_UNIQ_SORT[i as usize]
        classify_fn_sequence(uid, m)
        G_FN_CLS_KIND[i as usize] = G_RES_KIND
        G_FN_CLS_ARG1[i as usize] = G_RES_ARG1
        G_FN_CLS_ARG2[i as usize] = G_RES_ARG2
        if G_RES_KIND == 0 {
            cnt0 = cnt0 + 1
        } else if G_RES_KIND == 1 {
            cnt1 = cnt1 + 1
        } else if G_RES_KIND == 2 {
            cnt2 = cnt2 + 1
        } else {
            cnt3 = cnt3 + 1
        }
        i = i + 1
    }

    print("total_functions ")
    print_int(G_UNIQ_COUNT)
    print("\n")
    print("count_FIXED_AT_GEN2 ")
    print_int(cnt0)
    print("\n")
    print("count_DELAYED_FIXED ")
    print_int(cnt1)
    print("\n")
    print("count_PERIODIC ")
    print_int(cnt2)
    print("\n")
    print("count_UNSTABILIZED ")
    print_int(cnt3)
    print("\n")

    i = 0
    while i < G_UNIQ_COUNT {
        let uid = G_UNIQ_SORT[i as usize]
        print_uniq_name(uid)
        print(" ")
        print_class(G_FN_CLS_KIND[i as usize], G_FN_CLS_ARG1[i as usize], G_FN_CLS_ARG2[i as usize])
        print("\n")
        i = i + 1
    }
    0
}

fn main() -> i64 with Mut, IO, Div {
    sha256_init_k()
    let argc = arg_count()
    if argc < 2 {
        print("usage: orbit_slice [slice|audit] <elf> <map> | diff <a.tbl> <b.tbl> | classify <gen2.tbl> <gen3.tbl> ...\n")
        return 2
    }
    let cmd = get_arg(0)
    if str_lit_eq(cmd, "audit") {
        if argc != 3 {
            print("usage: orbit_slice audit <elf> <map>\n")
            return 2
        }
        return run_audit(get_arg(1), get_arg(2))
    }
    if str_lit_eq(cmd, "diff") {
        if argc != 3 {
            print("usage: orbit_slice diff <a.tbl> <b.tbl>\n")
            return 2
        }
        return run_diff(get_arg(1), get_arg(2))
    }
    if str_lit_eq(cmd, "classify") {
        if argc < 3 {
            print("usage: orbit_slice classify <gen2.tbl> <gen3.tbl> ...\n")
            return 2
        }
        return run_classify(argc)
    }
    if str_lit_eq(cmd, "slice") {
        if argc != 3 {
            print("usage: orbit_slice slice <elf> <map>\n")
            return 2
        }
        return run_slice(get_arg(1), get_arg(2))
    }
    if argc != 2 {
        print("usage: orbit_slice [slice] <elf> <map>\n")
        return 2
    }
    run_slice(get_arg(0), get_arg(1))
}
__ORBIT_END_SLICE_SIO__
[[ "$(sha "$WORK/orbit_slice.sio")" == "$SLICE_SIO_SHA" ]] || die slice_sio_sha_mismatch
cat <<'__ORBIT_END_PATCH__' > "$WORK/M4.patch"
# M4 (Archetype: semantic defect with E non-empty and trigger absent from corpus)
# Site: self-hosted/native/codegen_x86_linux.sio :: emit_builtin_read_file (builtin_id == 11)
# Trigger: read_file(path) builtin call.
# Reason: Prepends a leading newline (0x0a) at buf[0] and calls sys_read(fd, buf + 1, mmap_len - 2).
#         Inside S', read_file is called on the build compile path E (lex_file_to_globals,
#         module_frontend_load_import_file, module_frontend_named_import_terminal_is_type,
#         compile_scan_incomplete_assignment, read_env), while T_C is empty on corpus_200.txt.
#         seed (lean_single) emits gen1's own read_file cleanly, so gen1 = [[S']] runs healthy
#         read_file on the corpus (gen1 passes where M0 passes) and emits the mutated read_file
#         into gen2. gen2 then shifts every read source file by +1 line when building gen3
#         (shifting embedded SRCMAP line numbers in gen3's .rodata so gen2 != gen3), and fails
#         at least one corpus program (tests/run-pass/drift_gate_second_order_mean.sio, which
#         ends in `}` with no trailing newline so its closing brace is truncated).
# Base commit: f97c1e5c0f78b8c35ae2059871039db2f9772acf
diff --git a/self-hosted/native/codegen_x86_linux.sio b/self-hosted/native/codegen_x86_linux.sio
index 7ff0a38eb..6f549ad01 100644
--- a/self-hosted/native/codegen_x86_linux.sio
+++ b/self-hosted/native/codegen_x86_linux.sio
@@ -8494,8 +8494,11 @@ fn emit_builtin_read_file(nc: NativeCompiler) -> NativeCompiler with Mut, Panic,
     // sys_read(fd, buf, mmap_len - 1)  -- leaves the final zero byte as NUL terminator
     b = emit_byte(b, 0x48); b = emit_byte(b, 0x8b); b = emit_byte(b, 0x7d); b = emit_byte(b, 0xf0)  // mov rdi,[rbp-16] (fd)
     b = emit_byte(b, 0x48); b = emit_byte(b, 0x89); b = emit_byte(b, 0xc6)       // mov rsi,rax (buf)
+    b = emit_byte(b, 0xc6); b = emit_byte(b, 0x06); b = emit_byte(b, 0x0a)       // mov byte [rsi],0x0a
+    b = emit_byte(b, 0x48); b = emit_byte(b, 0xff); b = emit_byte(b, 0xc6)       // inc rsi (buf+1)
     b = emit_byte(b, 0x48); b = emit_byte(b, 0x8b); b = emit_byte(b, 0x55); b = emit_byte(b, 0xe0)  // mov rdx,[rbp-32] (mmap_len)
     b = emit_byte(b, 0x48); b = emit_byte(b, 0xff); b = emit_byte(b, 0xca)       // dec rdx (mmap_len-1)
+    b = emit_byte(b, 0x48); b = emit_byte(b, 0xff); b = emit_byte(b, 0xca)       // dec rdx (mmap_len-2)
     b = emit_byte(b, 0x31); b = emit_byte(b, 0xc0)                               // xor eax,eax (read)
     b = emit_byte(b, 0x0f); b = emit_byte(b, 0x05)                               // syscall
     // sys_close(fd)
__ORBIT_END_PATCH__
[[ "$(sha "$WORK/M4.patch")" == "$PATCH_SHA" ]] || die patch_sha_mismatch

# Checkout pinned commit into node-local scratch
d="$WORK/src"
git init -q "$d" || die init
git -C "$d" -c http.sslCAInfo="$CA" fetch -q --depth 1 --no-tags "$REMOTE" "$HEAD_FULL" > "$WORK/fetch.out" 2> "$WORK/fetch.err" || die fetch
git -C "$d" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD > "$WORK/checkout.out" 2> "$WORK/checkout.err" || die checkout
[[ "$(git -C "$d" rev-parse HEAD)" == "$HEAD_FULL" ]] || die head_mismatch
git -C "$d" apply "$WORK/M4.patch" > "$WORK/apply.out" 2> "$WORK/apply.err" || die patch_apply
rec "r-${ARM}-commit-${HEAD_FULL:0:12}-patch-${PATCH_SHA:0:12}"

# Build source-tracking lean_single seed from bootstrap ELF, then gen1 (Madaros)
export SOUNIO_STDLIB_PATH="$d/stdlib"
export SOUNIO_NV2_HANDLE_LOG2=28
BOOTSTRAP_ELF="$d/bin/souc-linux-x86_64"
[[ -x "$BOOTSTRAP_ELF" ]] || die missing_bootstrap_elf

( cd "$d" && ulimit -s 1572864 2>/dev/null || ulimit -s 524288 2>/dev/null || true; ulimit -v unlimited 2>/dev/null || true; \
  timeout --kill-after=30s 1800s "$BOOTSTRAP_ELF" "$d/self-hosted/compiler/lean_single.sio" "$WORK/gen_seed.elf" ) \
  < /dev/null > "$WORK/seed.out" 2> "$WORK/seed.err"
seed_rc=$?
track_rc "$seed_rc"
[[ $seed_rc -eq 0 && -s "$WORK/gen_seed.elf" ]] || die "seed_rc_$seed_rc"
chmod +x "$WORK/gen_seed.elf"
rec "r-${ARM}-seed-$(sha "$WORK/gen_seed.elf")"

( cd "$d" && ulimit -s 1572864 2>/dev/null || ulimit -s 524288 2>/dev/null || true; ulimit -v unlimited 2>/dev/null || true; \
  export SOUNIO_NV2_SYMBOL_MAP="$WORK/gen1.map"; \
  timeout --kill-after=30s 5400s "$WORK/gen_seed.elf" "$d/self-hosted/compiler/main.sio" "$WORK/gen1.elf" ) \
  < /dev/null > "$WORK/gen1.out" 2> "$WORK/gen1.err"
gen1_rc=$?
track_rc "$gen1_rc"
if [[ $gen1_rc -eq 124 || $gen1_rc -eq 137 ]]; then
  ctok="$(next_censor)"
  rec "r-${ARM}-gen1-${ctok}"
  exit "$worst_rc"
fi
[[ $gen1_rc -eq 0 && -s "$WORK/gen1.elf" ]] || die "gen1_rc_$gen1_rc"
chmod +x "$WORK/gen1.elf"
"$WORK/gen1.elf" --version > "$WORK/gen1_banner.out" 2> "$WORK/gen1_banner.err" || true
grep -q '^Madaros v' "$WORK/gen1_banner.out" || die gen1_not_madaros
rec "r-${ARM}-gen1-$(sha "$WORK/gen1.elf")"

# Build both slicers (C++23 and unmutated-Madaros-compiled Sounio)
g++ -std=c++23 -O2 -Wall -Wextra -pedantic -Werror "$WORK/orbit_slice.cpp" -o "$WORK/orbit_slice_cpp" > "$WORK/slice_cpp_build.out" 2> "$WORK/slice_cpp_build.err"
scpp_rc=$?; track_rc "$scpp_rc"; [[ $scpp_rc -eq 0 ]] || die slice_cpp_build
INST_MADAROS="$d/bin/madaros-linux-x86_64"
[[ -x "$INST_MADAROS" ]] || die missing_inst_madaros
"$INST_MADAROS" --version > "$WORK/inst_banner.out" 2> "$WORK/inst_banner.err" || true
grep -q '^Madaros v' "$WORK/inst_banner.out" || die inst_not_madaros
( cd "$d" && ulimit -s 524288 2>/dev/null || true; ulimit -v unlimited 2>/dev/null || true; \
  timeout --kill-after=10s 180s "$INST_MADAROS" build "$WORK/orbit_slice.sio" "$WORK/orbit_slice_sio" ) \
  < /dev/null > "$WORK/slice_sio_build.out" 2> "$WORK/slice_sio_build.err"
ssio_rc=$?; track_rc "$ssio_rc"; [[ $ssio_rc -eq 0 && -s "$WORK/orbit_slice_sio" ]] || die slice_sio_build
chmod +x "$WORK/orbit_slice_sio"

# Orbit self-compilations gen2..gen7
PREV_ELF="$WORK/gen1.elf"
TBL_ARGS=()
GEN_STATUS=()
GEN2_TIMED_OUT=0
for k in 2 3 4 5 6 7; do
  OUT_ELF="$WORK/gen${k}.elf"
  OUT_MAP="$WORK/gen${k}.map"
  ( cd "$d" && ulimit -s 1572864 2>/dev/null || ulimit -s 524288 2>/dev/null || true; ulimit -v unlimited 2>/dev/null || true; \
    export SOUNIO_NV2_SYMBOL_MAP="$OUT_MAP"; \
    timeout --kill-after=30s 5400s "$PREV_ELF" build "$d/self-hosted/compiler/main.sio" "$OUT_ELF" ) \
    < /dev/null > "$WORK/gen${k}.out" 2> "$WORK/gen${k}.err"
  gk_rc=$?
  track_rc "$gk_rc"
  if [[ $gk_rc -eq 124 || $gk_rc -eq 137 ]]; then
    ctok="$(next_censor)"
    rec "r-${ARM}-gen${k}-${ctok}"
    [[ $k -ge 3 ]] && rec "r-${ARM}-fnchanged-gen${k}-$(next_censor)"
    GEN_STATUS+=("gen${k}=$ctok")
    [[ $k -eq 2 ]] && GEN2_TIMED_OUT=1
    break
  fi
  if [[ $gk_rc -ne 0 || ! -s "$OUT_ELF" ]]; then
    rec "r-${ARM}-gen${k}-FAILED_RC_${gk_rc}"
    GEN_STATUS+=("gen${k}=FAILED_RC_${gk_rc}")
    break
  fi
  chmod +x "$OUT_ELF"
  gk_sha="$(sha "$OUT_ELF")"
  rec "r-${ARM}-gen${k}-${gk_sha}"
  GEN_STATUS+=("gen${k}=$gk_sha")

  "$WORK/orbit_slice_cpp" slice "$OUT_ELF" "$OUT_MAP" > "$WORK/gen${k}.cpp.tbl" 2> "$WORK/gen${k}.slice_cpp.err"
  track_rc "$?"
  "$WORK/orbit_slice_cpp" audit "$OUT_ELF" "$OUT_MAP" > "$WORK/gen${k}.audit.txt" 2> "$WORK/gen${k}.audit_cpp.err"
  track_rc "$?"
  if [[ -x "$WORK/orbit_slice_sio" ]]; then
    "$WORK/orbit_slice_sio" slice "$OUT_ELF" "$OUT_MAP" > "$WORK/gen${k}.sio.tbl" 2> "$WORK/gen${k}.slice_sio.err"
    track_rc "$?"
    if cmp -s "$WORK/gen${k}.cpp.tbl" "$WORK/gen${k}.sio.tbl"; then
      rec "r-${ARM}-sliceagree-gen${k}-ok"
    else
      rec "r-${ARM}-sliceagree-gen${k}-MISMATCH"
      track_rc 1
    fi
  fi
  TBL_ARGS+=("$WORK/gen${k}.cpp.tbl")
  if [[ $k -ge 3 && -s "$WORK/gen$((k-1)).cpp.tbl" && -s "$WORK/gen${k}.cpp.tbl" ]]; then
    "$WORK/orbit_slice_cpp" diff "$WORK/gen$((k-1)).cpp.tbl" "$WORK/gen${k}.cpp.tbl" > "$WORK/diff_gen${k}.txt" 2> "$WORK/diff_gen${k}.err"
    track_rc "$?"
    fnchg="$(awk '/^fnchanged /{print $2; exit}' "$WORK/diff_gen${k}.txt")"
    rec "r-${ARM}-fnchanged-gen${k}-${fnchg:-ERR}"
  fi
  PREV_ELF="$OUT_ELF"
done

if [[ ${#TBL_ARGS[@]} -ge 2 ]]; then
  "$WORK/orbit_slice_cpp" classify "${TBL_ARGS[@]}" > "$WORK/classify_cpp.txt" 2> "$WORK/classify_cpp.err"
  track_rc "$?"
  if [[ -x "$WORK/orbit_slice_sio" ]]; then
    "$WORK/orbit_slice_sio" classify "${TBL_ARGS[@]}" > "$WORK/classify_sio.txt" 2> "$WORK/classify_sio.err"
    track_rc "$?"
    cmp -s "$WORK/classify_cpp.txt" "$WORK/classify_sio.txt" || track_rc 1
  fi
fi

# Evaluate fixed 200-program run-pass corpus on gen1 and gen2 (in-shell to preserve worst_rc & censor_seq)
LAST_PASS=0
LAST_FAIL=0
LAST_CEN=0
run_corpus_with() {
  local label="$1" compiler="$2"
  local pass=0 fail=0 censored=0 idx=0
  : > "$WORK/corpus_${label}_results.txt"
  while IFS= read -r relpath; do
    [[ -n "$relpath" ]] || continue
    idx=$((idx + 1))
    local test_elf="$WORK/corpus_bin.elf"
    rm -f "$test_elf"
    ( cd "$d" && ulimit -s 524288 2>/dev/null || true; ulimit -v unlimited 2>/dev/null || true; \
      timeout --kill-after=10s 90s "$compiler" build "$relpath" "$test_elf" ) \
      < /dev/null > "$WORK/corpus_logs/${label}_${idx}.comp.out" 2> "$WORK/corpus_logs/${label}_${idx}.comp.err"
    local crc=$?
    track_rc "$crc"
    if [[ $crc -eq 124 || $crc -eq 137 ]]; then
      censored=$((censored + 1))
      printf '%s %s %s\n' "$relpath" COMP_TIMEOUT "$(next_censor)" >> "$WORK/corpus_${label}_results.txt"
      continue
    fi
    if [[ $crc -ne 0 || ! -s "$test_elf" ]]; then
      fail=$((fail + 1))
      printf '%s COMP_FAIL rc=%d\n' "$relpath" "$crc" >> "$WORK/corpus_${label}_results.txt"
      continue
    fi
    chmod +x "$test_elf"
    ( cd "$d" && timeout --kill-after=5s 20s "$test_elf" ) \
      < /dev/null > "$WORK/corpus_logs/${label}_${idx}.run.out" 2> "$WORK/corpus_logs/${label}_${idx}.run.err"
    local rrc=$?
    rm -f "$test_elf"
    track_rc "$rrc"
    if [[ $rrc -eq 124 || $rrc -eq 137 ]]; then
      censored=$((censored + 1))
      printf '%s %s %s\n' "$relpath" RUN_TIMEOUT "$(next_censor)" >> "$WORK/corpus_${label}_results.txt"
    elif [[ $rrc -eq 0 ]]; then
      pass=$((pass + 1))
      printf '%s PASS\n' "$relpath" >> "$WORK/corpus_${label}_results.txt"
    else
      fail=$((fail + 1))
      printf '%s RUN_FAIL rc=%d\n' "$relpath" "$rrc" >> "$WORK/corpus_${label}_results.txt"
    fi
  done < "$WORK/corpus_200.txt"
  LAST_PASS=$pass
  LAST_FAIL=$fail
  LAST_CEN=$censored
}

run_corpus_with gen1 "$WORK/gen1.elf"
rec "r-${ARM}-gen1corpus-${LAST_PASS}-${LAST_FAIL}-${LAST_CEN}"
if [[ -x "$WORK/gen2.elf" ]]; then
  run_corpus_with gen2 "$WORK/gen2.elf"
  rec "r-${ARM}-corpus-${LAST_PASS}-${LAST_FAIL}-${LAST_CEN}"
elif [[ $GEN2_TIMED_OUT -eq 1 ]]; then
  ctok="$(next_censor)"
  rec "r-${ARM}-corpus-0-0-${ctok}"
else
  rec "r-${ARM}-corpus-0-200-0"
fi

printf '%s\n' "${GEN_STATUS[@]:-}" > "$WORK/orbit_summary.txt"
publish
exit "$worst_rc"
__CA_BUNDLE__
