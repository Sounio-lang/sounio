/-
Axiom report for the headline theorems of the `formal/` package.

Not a library root: it is run by `scripts/ci/lean_axiom_report.sh` in the CI
`lean-proofs` job (`lake build <modules>` then `lake env lean AxiomReport.lean`),
so the job log carries the real `#print axioms` output. formal/AXIOM_INVENTORY.md
points here instead of restating a result it cannot regenerate.
-/
import Lean.Elab.Print
import OntologyELPlusClosureComplete
import ElfLinker
import TypeChecker
import TrustSemiring
import EpistemicSafety
import EpistemicStat
import EpistemicJoint
import SCCore
import SCRev
import SCSelective
import SCAnytimeRung3Num
import SCNonCommutativeTriad
import SCCyberneticLoop
import SCReversibleAffineDoob
import SCSpatialReproducibleFpga
import SCPersistentF32
import SCServiceInformation
import SCWordInformation
import SCInformationContract
import SCInformationInverse
import SCInformationAffine
import SCInformationRecovery
import SCInformationPipeline
import SCInformationPacked
import SCInformationForward
import SCInformationFrame
import NonAssocHessian
import SCStructureConstantCert
import SCLinearEffectMultiplicity
import SCTriadIntegrity
import SCZeroAxiomDotSyndrome
import SCEpistemicSiliconTriad
import SCPureKernelTCB
import SCSyndromeSelectiveEpistemic
import SCConvergenceDetector
import SCXorZeroEncounter
import SCEpistemicFermentation
import SCSparkPairArbiter
import Epistemic
import SecondOrderGUM
import CorrelationPSD
import TypeCheckerSoundness
import OctonionAlgebra
import OctonionGraph
import FreeConvolveRTransform
import GradientTopologyBridge
import N26FactorModel
import N26Certificate
import N26GroupModel

-- EL+ saturation: complete and sound w.r.t. the derivation calculus `Der`.
#print axioms Sounio.OntologyELPlus.subBPlusC_iff
#print axioms Sounio.OntologyELPlus.conflictBPlusC_iff

-- ELF linker table (formal/README.md).
#print axioms Sounio.ElfLinker.sections_non_overlapping
#print axioms Sounio.ElfLinker.sections_offset_monotone
#print axioms Sounio.ElfLinker.section_align_respected
#print axioms Sounio.ElfLinker.symbol_within_section
#print axioms Sounio.ElfLinker.symbol_unique_name
#print axioms Sounio.ElfLinker.reloc_target_valid_thm
#print axioms Sounio.ElfLinker.reloc_offset_within_section
#print axioms Sounio.ElfLinker.reloc_symbol_valid

-- Type checker table (formal/README.md).
#print axioms Sounio.TypeChecker.subtype_refl
#print axioms Sounio.TypeChecker.subtype_trans
#print axioms Sounio.TypeChecker.knowledge_covariant
#print axioms Sounio.TypeChecker.fn_contravariant_arg
#print axioms Sounio.TypeChecker.fn_covariant_ret
#print axioms Sounio.TypeChecker.knowledge_unwrap_sub
#print axioms Sounio.TypeChecker.check_implies_infer
#print axioms Sounio.TypeChecker.no_effect_leakage

-- Provenance trust semiring (ADR-016 decision 12): tropical^3, and the rejected lexicographic design.
#print axioms Trust.distrib
#print axioms Trust.absorb
#print axioms Trust.plus_idem
#print axioms Trust.times_wf
#print axioms Trust.lex_not_distrib

-- Epistemic safety of the minimal Knowledge/Contest calculus (ADR-016 decisions 2 and 4).
#print axioms Epi.safety
#print axioms Epi.meet_no_silent
#print axioms Epi.meet_refuses
#print axioms Epi.resolve_identifiable
#print axioms Epi.resolve_refuses_both

-- Enumerate compiled declarations so helper, private, and witness theorems
-- are all covered automatically. Other models retain their headline reports.
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  let allowed := [`propext, `Classical.choice, `Quot.sound]
  let modules := [`N26FactorModel, `N26Certificate, `N26GroupModel]
  let root : System.FilePath := "."
  let listed := modules.map fun name =>
    (root / (name.toString.replace "." "/" ++ ".lean")).normalize
  let paths ← root.walkDir (fun dir => pure (dir.fileName != some ".lake"))
  for path in paths do
    if path.extension == some "lean" && path.components.any (·.startsWith "N26") then
      unless listed.contains path.normalize do
        throwError "Unlisted N-26 audit module {path}"
  let mut count : Nat := 0
  for mod in modules do
    let some idx := env.getModuleIdx? mod | throwError "Missing N-26 module {mod}"
    let names := (env.constants.toList.filterMap fun (name, info) =>
      if env.getModuleIdxFor? name == some idx && (info.isTheorem || info.isAxiom) then
        some name
      else none).mergeSort Name.lt
    if names.isEmpty then
      throwError "Missing N-26 theorems in {mod}"
    for name in names do
      elabCommand (← `(#print axioms $(mkIdent name)))
      let axioms ← Lean.collectAxioms name
      for ax in axioms do
        unless allowed.contains ax do
          logError m!"N-26 theorem {name} depends on unexpected axiom {ax}"
      count := count + 1
  logInfo m!"N-26 theorem count: {count}"

-- Statistical layer: E_n policy, exact on squares (ADR-016 decision 3).
#print axioms Epi.Stat.meet_sound
#print axioms Epi.Stat.meet_refuses
#print axioms Epi.Stat.consistent_comm
#print axioms Epi.Stat.consistent_mono

-- Joint layers and the statistical contest (ADR-016 decisions 2-4).
#print axioms Epi.Joint.meet_sound
#print axioms Epi.Joint.meet_ok_interval
#print axioms Epi.Joint.meet_refuses_certified
#print axioms Epi.Joint.meet_refuses_statistical
#print axioms Epi.Joint.resolve_identifiable
#print axioms Epi.Joint.resolve_refuses_both

-- ADR-032 step 1: Sounio Core fragment, theorems (a) and (b).
#print axioms SCCore.sc_sound
#print axioms SCCore.require_never_imprecise
#print axioms SCCore.requireExact_never_imprecise
#print axioms SCCore.consistent_never_conflict
#print axioms SCCore.opaque_refused_at_require
#print axioms SCCore.proj_carries_field_set
#print axioms SCCore.consistentB_sound
#print axioms SCCore.consistent_perm

-- ADR-032 Amendment A1: declared Knightian identity, release of E230 by proved cancellation.
#print axioms SCCore.normF_releasing_coeff
#print axioms SCCore.normF_nonreleasing
#print axioms SCCore.require_refused_iff
#print axioms SCCore.author_never_releases
#print axioms SCCore.no_invented_cancellation
#print axioms SCCore.author_knight_refused
#print axioms SCCore.author_sub_self_refused
#print axioms SCCore.w1_quantity_self
#print axioms SCCore.w2_quantity_shared
#print axioms SCCore.w2_io_distinct
#print axioms SCCore.w2_io_same
#print axioms SCCore.w2_author_same
#print axioms SCCore.w3_distinct_names
#print axioms SCCore.zd_scale_zero

-- ADR-037 Station R4: SC_rev reversible & counterfactual calculus.
#print axioms Sounio.SCRev.affine_disjoint_sound
#print axioms Sounio.SCRev.affineDisjoint_bool_sound
#print axioms Sounio.SCRev.place_disjoint_sound
#print axioms Sounio.SCRev.sc_rev_involution
#print axioms Sounio.SCRev.sc_rev_bijection
#print axioms Sounio.SCRev.sc_rev_bijection_rev
#print axioms Sounio.SCRev.evalRev_preserves_disjoint_cond
#print axioms Sounio.SCRev.qlift_rn_determinism
#print axioms Sounio.SCRev.temporal_seal_monotone
#print axioms Sounio.SCRev.rollback_refused_when_sealed
#print axioms Sounio.SCRev.counterfactual_store_preservation
#print axioms Sounio.SCRev.zd_clinical_noninterference
#print axioms Sounio.SCRev.zd_sedenion_noninterference
#print axioms Sounio.SCRev.obskey_forward_invert_releases
#print axioms Sounio.SCRev.author_forward_invert_never_releases
#print axioms Sounio.SCRev.lint_vs_refinement_discriminant

-- ADR-038: Selective Epistemic Inference, Column-Space Sufficiency, and Reachability Tubes.
#print axioms Sounio.SCSelective.fuse_unselected_sound
#print axioms Sounio.SCSelective.filter_discard_shared_calibrator_refused
#print axioms Sounio.SCSelective.two_stage_individual_accepted
#print axioms Sounio.SCSelective.two_stage_cohort_refused
#print axioms Sounio.SCSelective.adr038_qc_contrast_zero_on_joint
#print axioms Sounio.SCSelective.adr038_qc_contrast_nonzero_on_seq
#print axioms Sounio.SCSelective.adr038_rank2_summary_hits_blue
#print axioms Sounio.SCSelective.iterN_inv_cancel
#print axioms Sounio.SCSelective.tube_disjoint_falsifies_trajectory
#print axioms Sounio.SCSelective.affine_backward_exact
#print axioms Sounio.SCSelective.moore_width_doubles
#print axioms Sounio.SCSelective.sol_corrupt_affine_disjoint_moore_overlaps

-- ADR-039: Anytime Ville Supermartingales, Rung-3 Abduction, and Numerical Epistemic Sources.
#print axioms Sounio.SCAnytimeRung3Num.fixed_horizon_optional_stopping_refused
#print axioms Sounio.SCAnytimeRung3Num.anytime_ville_optional_stopping_accepted
#print axioms Sounio.SCAnytimeRung3Num.optional_stopping_inflates_fixed_alpha
#print axioms Sounio.SCAnytimeRung3Num.two_step_supermartingale_optional_stopping
#print axioms Sounio.SCAnytimeRung3Num.ville_two_step_maximal_bound
#print axioms Sounio.SCAnytimeRung3Num.evalue_convex_fusion_valid
#print axioms Sounio.SCAnytimeRung3Num.product_dependent_evalue_invalid
#print axioms Sounio.SCAnytimeRung3Num.confounded_observe_refused
#print axioms Sounio.SCAnytimeRung3Num.unabducted_nonmodular_refused
#print axioms Sounio.SCAnytimeRung3Num.rung3_modular_abducted_accepted
#print axioms Sounio.SCAnytimeRung3Num.indication_confounding_paradox
#print axioms Sounio.SCAnytimeRung3Num.rung3_abduct_intervene_exact
#print axioms Sounio.SCAnytimeRung3Num.stripped_numerical_source_refused
#print axioms Sounio.SCAnytimeRung3Num.tracked_numerical_source_accepted
#print axioms Sounio.SCAnytimeRung3Num.allocator_regime_witness
#print axioms Sounio.SCAnytimeRung3Num.compute_dominates_no_wetlab_flip
#print axioms Sounio.SCAnytimeRung3Num.richardson_p2_cancels_leading_order
#print axioms Sounio.SCAnytimeRung3Num.naive_discretization_mse_floor

-- ADR-040 Pillar 4: Event-Preserving vs Source-Only Selective Typing & 4-Outcome Rademacher Pair.
#print axioms Sounio.SCSelective.rademacher_prior_centered_and_uncorrelated
#print axioms Sounio.SCSelective.rademacher_or_gt15_breaks_mean_and_cov
#print axioms Sounio.SCSelective.rademacher_eq_preserves_mean_shifts_cov_plus1
#print axioms Sounio.SCSelective.symmetric_event_pair_sum_zero
#print axioms Sounio.SCSelective.no_source_only_classifier_separates_rademacher_pair

-- ADR-041: Non-Commutative Epistemic Triad (η × θ × ι).
#print axioms Sounio.SCNonCommutativeTriad.rademacher3_prior_uncorrelated
#print axioms Sounio.SCNonCommutativeTriad.rademacher3_chained_colliders_marginals_intact
#print axioms Sounio.SCNonCommutativeTriad.rademacher3_chained_colliders_cov13_plus1
#print axioms Sounio.SCNonCommutativeTriad.disconnected_symmetric_filters_preserve_cov0
#print axioms Sounio.SCNonCommutativeTriad.moralReach_cut_by_mediator
#print axioms Sounio.SCNonCommutativeTriad.no_flat_mask_separates_chain_from_disconnected
#print axioms Sounio.SCNonCommutativeTriad.stratify_mediator_restores_cov0
#print axioms Sounio.SCNonCommutativeTriad.jensen_reciprocal_bias_exceeds_se
#print axioms Sounio.SCNonCommutativeTriad.mendelian_mixture_saturates_cantelli_exact
#print axioms Sounio.SCNonCommutativeTriad.rare_mendelian_gaussian_fails_cantelli_catches
#print axioms Sounio.SCNonCommutativeTriad.pireus_ptx_day4_day5_deadzone_coalescence
#print axioms Sounio.SCNonCommutativeTriad.pireus_q17_scale_eliminates_deadzone
#print axioms Sounio.SCNonCommutativeTriad.reversible_transcript_bijection
#print axioms Sounio.SCNonCommutativeTriad.reversible_transcript_unique_single_fault
#print axioms Sounio.SCNonCommutativeTriad.sumWeightedErr_le_sumL1Eps
#print axioms Sounio.SCNonCommutativeTriad.backward_quant_tube_decision_invariance

-- ADR-042: Closed-Loop Cybernetic Epistemics (κ × λ × μ).
#print axioms Sounio.SCCyberneticLoop.packObs_injective_in_band
#print axioms Sounio.SCCyberneticLoop.packObs_noninjective_counterexample
#print axioms Sounio.SCCyberneticLoop.syndrome2_rev_involution
#print axioms Sounio.SCCyberneticLoop.syndrome2_o1_unique_single_fault
#print axioms Sounio.SCCyberneticLoop.sol_day4_o1_closed_form_recovery
#print axioms Sounio.SCCyberneticLoop.one_moment_syndrome_ambiguous_time
#print axioms Sounio.SCCyberneticLoop.two_fault_linear_spoof_caught_by_nonlinear_pireus
#print axioms Sounio.SCCyberneticLoop.feistel_rev_adjoint_primal_exact
#print axioms Sounio.SCCyberneticLoop.qlift_no_jump_within_margin
#print axioms Sounio.SCCyberneticLoop.ste_sign_flip_counterexample
#print axioms Sounio.SCCyberneticLoop.clarke_quant_tube_encloses_discrete_diff
#print axioms Sounio.SCCyberneticLoop.clarke_amortized_jump_preserves_sign
#print axioms Sounio.SCCyberneticLoop.mean_fallback_poisons_rare_mendelian_pm
#print axioms Sounio.SCCyberneticLoop.tdm_without_genotyping_preserves_mendelian_tail
#print axioms Sounio.SCCyberneticLoop.optimal_tdm_window_separates_straddling_curves
#print axioms Sounio.SCCyberneticLoop.post_seal_prescription_futile

-- ADR-043: Reversible Affine Contractors, Endogenous Clock Filtration & Doob Discharge, and Lower-Seal Envelopes (ξ × ν × ο).
#print axioms Sounio.SCReversibleAffineDoob.pkDepotStep_inv_left
#print axioms Sounio.SCReversibleAffineDoob.pkDepotStep_inv_right
#print axioms Sounio.SCReversibleAffineDoob.ediv2_chebyshev_bounds
#print axioms Sounio.SCReversibleAffineDoob.affine1_interval_sound
#print axioms Sounio.SCReversibleAffineDoob.naive_ia_admits_negative_dark_mass
#print axioms Sounio.SCReversibleAffineDoob.dark_depot_exact_preimage_15_16_17
#print axioms Sounio.SCReversibleAffineDoob.bidirectional_disjoint_meet_falsifies_all
#print axioms Sounio.SCReversibleAffineDoob.dropped_ulp_radius_false_falsification
#print axioms Sounio.SCReversibleAffineDoob.strut_fracture_day1_day2_contradiction
#print axioms Sounio.SCReversibleAffineDoob.preferential_clock_fixed_days_centered
#print axioms Sounio.SCReversibleAffineDoob.preferential_clock_induces_bias_and_cov
#print axioms Sounio.SCReversibleAffineDoob.doob_fresh_innovation_zero_mean
#print axioms Sounio.SCReversibleAffineDoob.doob_kalman_projected_innovation_zero_mean
#print axioms Sounio.SCReversibleAffineDoob.set_contraction_stopping_time_invariant
#print axioms Sounio.SCReversibleAffineDoob.autocatalytic_mean_seal_fails_fast_tail
#print axioms Sounio.SCReversibleAffineDoob.lower_seal_envelope_sound

-- ADR-044: Verified Spatial Compilation of Reproducible Floating-Point Reductions.
#print axioms Sounio.SCSpatialReproducibleFpga.mii_lower_bound_sound
#print axioms Sounio.SCSpatialReproducibleFpga.fadd32_250mhz_ii1_infeasible
#print axioms Sounio.SCSpatialReproducibleFpga.bram_4read_2port_ii1_infeasible
#print axioms Sounio.SCSpatialReproducibleFpga.kulisch_carry_deferred_ii1_feasible
#print axioms Sounio.SCSpatialReproducibleFpga.f32_two_limb_split_exact
#print axioms Sounio.SCSpatialReproducibleFpga.kulisch10_no_i64_overflow_2p30
#print axioms Sounio.SCSpatialReproducibleFpga.kulisch10_merge_comm
#print axioms Sounio.SCSpatialReproducibleFpga.kulisch10_merge_assoc
#print axioms Sounio.SCSpatialReproducibleFpga.kulisch10_merge_val_hom
#print axioms Sounio.SCSpatialReproducibleFpga.evalTree10_eq_evalList10
#print axioms Sounio.SCSpatialReproducibleFpga.evalList10_perm
#print axioms Sounio.SCSpatialReproducibleFpga.kulisch_tree_partition_invariance
#print axioms Sounio.SCSpatialReproducibleFpga.interleaved_float_breaks_reproducibility
#print axioms Sounio.SCSpatialReproducibleFpga.double_rounding_loop_diverges
#print axioms Sounio.SCSpatialReproducibleFpga.subnormal_sum_zero_ulp

-- HR11.1 normalized word observations
#print axioms Sounio.SCWordInformation.affine_keep
#print axioms Sounio.SCWordInformation.affine_loss
#print axioms Sounio.SCWordInformation.affine_side
#print axioms Sounio.SCWordInformation.xor_keep
#print axioms Sounio.SCWordInformation.xor_loss
#print axioms Sounio.SCWordInformation.xor_side

-- HR11.0 information preserved by service observations
#print axioms Sounio.SCServiceInformation.same_equivalence
#print axioms Sounio.SCServiceInformation.singleton_classes
#print axioms Sounio.SCServiceInformation.insert_class
#print axioms Sounio.SCServiceInformation.remove_class
#print axioms Sounio.SCServiceInformation.query_class
#print axioms Sounio.SCServiceInformation.step_class
#print axioms Sounio.SCServiceInformation.final_class
#print axioms Sounio.SCServiceInformation.history_class
#print axioms Sounio.SCServiceInformation.valid_history_class
#print axioms Sounio.SCServiceInformation.forgotten_input
#print axioms Sounio.SCServiceInformation.tiny_value
#print axioms Sounio.SCServiceInformation.one_value
#print axioms Sounio.SCServiceInformation.initial_value
#print axioms Sounio.SCServiceInformation.translated_value
#print axioms Sounio.SCServiceInformation.tiny_rne
#print axioms Sounio.SCServiceInformation.translated_rne
#print axioms Sounio.SCServiceInformation.tiny_category
#print axioms Sounio.SCServiceInformation.finite_observation
#print axioms Sounio.SCServiceInformation.initial_bits
#print axioms Sounio.SCServiceInformation.translated_bits
#print axioms Sounio.SCServiceInformation.initial_injective
#print axioms Sounio.SCServiceInformation.translated_injective
#print axioms Sounio.SCServiceInformation.restored
#print axioms Sounio.SCServiceInformation.rounded_not_injective
#print axioms Sounio.SCServiceInformation.reset_not_injective
#print axioms Sounio.SCServiceInformation.final_injective_iff
#print axioms Sounio.SCServiceInformation.history_injective_iff
#print axioms Sounio.SCServiceInformation.ensemble_classes
#print axioms Sounio.SCServiceInformation.ensemble_valid
#print axioms Sounio.SCServiceInformation.recovery_class
#print axioms Sounio.SCServiceInformation.inventory_collision
#print axioms Sounio.SCServiceInformation.no_membership_decoder
#print axioms Sounio.SCServiceInformation.saved_reset
#print axioms Sounio.SCServiceInformation.overwrite_class
#print axioms Sounio.SCServiceInformation.tagged_injective
#print axioms Sounio.SCServiceInformation.swap_reset
#print axioms Sounio.SCServiceInformation.discard_saved_not_injective

-- HR11–12: public recovery theorems, including frame rejection and round trip.
#print axioms Sounio.SCInformationContract.table
#print axioms Sounio.SCInformationContract.collision
#print axioms Sounio.SCInformationContract.recovery
#print axioms Sounio.SCInformationContract.fixed_side
#print axioms Sounio.SCInformationContract.unconditional
#print axioms Sounio.SCInformationContract.needs_side
#print axioms Sounio.SCInformationContract.certified_given
#print axioms Sounio.SCInformationContract.certified_alone
#print axioms Sounio.SCInformationAffine.normalized
#print axioms Sounio.SCInformationAffine.odd_unit
#print axioms Sounio.SCInformationAffine.certified
#print axioms Sounio.SCInformationAffine.fixed_collision
#print axioms Sounio.SCInformationAffine.even_collision
#print axioms Sounio.SCInformationAffine.side_collision
#print axioms Sounio.SCInformationRecovery.tag_range
#print axioms Sounio.SCInformationRecovery.reassemble
#print axioms Sounio.SCInformationRecovery.lower_bound
#print axioms Sounio.SCInformationRecovery.record_eq
#print axioms Sounio.SCInformationRecovery.certified
#print axioms Sounio.SCInformationRecovery.minimal_bits
#print axioms Sounio.SCInformationPipeline.append_correct
#print axioms Sounio.SCInformationPipeline.fold_correct
#print axioms Sounio.SCInformationPipeline.collapse_correct
#print axioms Sounio.SCInformationPipeline.certified_pipeline
#print axioms Sounio.SCInformationPipeline.minimal_bits
#print axioms Sounio.SCInformationPipeline.compose_width
#print axioms Sounio.SCInformationPipeline.width_witness
#print axioms Sounio.SCInformationPipeline.fold_width
#print axioms Sounio.SCInformationPipeline.global_width
#print axioms Sounio.SCInformationPacked.counts
#print axioms Sounio.SCInformationPacked.roundtrip
#print axioms Sounio.SCInformationPacked.recovery
#print axioms Sounio.SCInformationPacked.frame
#print axioms Sounio.SCInformationForward.empty
#print axioms Sounio.SCInformationForward.specialize
#print axioms Sounio.SCInformationForward.invariant
#print axioms Sounio.SCInformationForward.decode
#print axioms Sounio.SCInformationForward.different_banks
#print axioms Sounio.SCInformationFrame.reject
#print axioms Sounio.SCInformationFrame.roundtrip
#print axioms Sounio.SCInformationFrame.join

-- HR10.4 persistent session specification
#print axioms Sounio.SCPersistentF32.finite_decode_exact
#print axioms Sounio.SCPersistentF32.rebuild_exact
#print axioms Sounio.SCPersistentF32.add_sub
#print axioms Sounio.SCPersistentF32.sub_add
#print axioms Sounio.SCPersistentF32.rebuild_perm
#print axioms Sounio.SCPersistentF32.remove_one
#print axioms Sounio.SCPersistentF32.trace_refines_rebuild
#print axioms Sounio.SCPersistentF32.capacity_preserved
#print axioms Sounio.SCPersistentF32.query_neutral
#print axioms Sounio.SCPersistentF32.reset_erases
#print axioms Sounio.SCPersistentF32.repeated_query_remove
#print axioms Sounio.SCPersistentF32.reset_idempotent
#print axioms Sounio.SCPersistentF32.reset_replay
#print axioms Sounio.SCPersistentF32.lost_ack_blocks_retry
#print axioms Sounio.SCPersistentF32.fenced_recovery
#print axioms Sounio.SCPersistentF32.shifted_bound
#print axioms Sounio.SCPersistentF32.limb_bound
#print axioms Sounio.SCPersistentF32.delta_bound
#print axioms Sounio.SCPersistentF32.rebuilt_bound
#print axioms Sounio.SCPersistentF32.raw_limb_fits
#print axioms Sounio.SCPersistentF32.counter_bound
#print axioms Sounio.SCPersistentF32.exact_carry
#print axioms Sounio.SCPersistentF32.carry_fits

-- ADR-045: Certified Algebraic Laws from Structure Constants & Constructive Fano Decidability.
#print axioms Sounio.NonAssocHessian.sum_parity_misclassifies_fano_123_and_nonfano_124
#print axioms Sounio.NonAssocHessian.door_beta_fano_naive_eq_corrected
#print axioms Sounio.SCStructureConstantCert.certComm_sound
#print axioms Sounio.SCStructureConstantCert.certAssoc_sound
#print axioms Sounio.SCStructureConstantCert.polarized_left_alt_sound
#print axioms Sounio.SCStructureConstantCert.polarized_flex_sound
#print axioms Sounio.SCStructureConstantCert.support_mask_reassoc_sound
#print axioms Sounio.SCStructureConstantCert.quat_cd2_laws_certified
#print axioms Sounio.SCStructureConstantCert.oct_cd3_laws_certified_168
#print axioms Sounio.SCStructureConstantCert.sed_cd4_laws_certified_1848_flex
#print axioms Sounio.SCStructureConstantCert.sedenion_basis_square_trap
#print axioms Sounio.SCStructureConstantCert.corrupted_octonion_sign_flip_breaks_polarized_alt
#print axioms Sounio.SCStructureConstantCert.sed_primitive_zd_vertices_84_assessors_42_boxkites_7
#print axioms Sounio.SCStructureConstantCert.sed_annihilating_pairs_336_projective_168
#print axioms Sounio.SCStructureConstantCert.sedenion_subsupport_cert_discriminates
#print axioms Sounio.SCStructureConstantCert.exact_int_zd_pair_annihilates
#print axioms Sounio.SCStructureConstantCert.ieee754_zd_collapse_sound_iff_finite_product

-- ADR-046: Continuation Multiplicity Intervals x Substructural Linear/Affine Resources.
#print axioms Sounio.SCLinearEffectMultiplicity.never_contains_iff
#print axioms Sounio.SCLinearEffectMultiplicity.once_contains_iff
#print axioms Sounio.SCLinearEffectMultiplicity.atMostOnce_contains_iff
#print axioms Sounio.SCLinearEffectMultiplicity.iseq_sound
#print axioms Sounio.SCLinearEffectMultiplicity.ijoin_sound_left
#print axioms Sounio.SCLinearEffectMultiplicity.ijoin_sound_right
#print axioms Sounio.SCLinearEffectMultiplicity.oiseq_sound
#print axioms Sounio.SCLinearEffectMultiplicity.oijoin_sound_left
#print axioms Sounio.SCLinearEffectMultiplicity.oijoin_sound_right
#print axioms Sounio.SCLinearEffectMultiplicity.analyzeClause_sound
#print axioms Sounio.SCLinearEffectMultiplicity.clauseInterval_sound
#print axioms Sounio.SCLinearEffectMultiplicity.early_return_abandon_witness
#print axioms Sounio.SCLinearEffectMultiplicity.early_return_balanced_resume_witness
#print axioms Sounio.SCLinearEffectMultiplicity.linear_conservation_exact_once
#print axioms Sounio.SCLinearEffectMultiplicity.affine_conservation_single_shot
#print axioms Sounio.SCLinearEffectMultiplicity.ctx_affine_conservation_single_shot
#print axioms Sounio.SCLinearEffectMultiplicity.compensated_abort_linear_conservation
#print axioms Sounio.SCLinearEffectMultiplicity.linear_leak_and_duplication_refutations
#print axioms Sounio.SCLinearEffectMultiplicity.n_step_interprocedural_once_conservation

-- ADR-047: Axiom-demolition verification (Epistemic, HessianAD, SecondOrderGUM, TypeCheckerSoundness, OctonionAlgebra) + SCTriadIntegrity.
#print axioms Sounio.Epistemic.bold_eps_nonneg
#print axioms Sounio.Epistemic.bold_resting_state_zero
#print axioms Sounio.Epistemic.gemm_row_eps_nonneg
#print axioms Sounio.SecondOrderGUM.second_order_dominates_first_order_rat
#print axioms Sounio.CorrelationPSD.checkPSD_iff
#print axioms Sounio.TypeCheckerSoundness.check_ep_implies_eval_bounded
#print axioms Sounio.FreeConvolveRTransform.free_convolve_comm
#print axioms Sounio.GradientTopologyBridge.canary_gtt_corresponds_rat
#print axioms Sounio.OctonionAlgebra.oct_left_alternative
#print axioms Sounio.OctonionAlgebra.oct_moufang_middle
#print axioms Sounio.OctonionAlgebra.oct_norm_multiplicative
#print axioms Sounio.OctonionGraph.prodNormSq_append
#print axioms Sounio.OctonionGraph.evalTree_normSq_eq_prodLeaves
#print axioms Sounio.OctonionGraph.path_product_norm_invariant
#print axioms Sounio.OctonionGraph.left_right_norm_equal
#print axioms Sounio.OctonionGraph.four_element_all_equal
#print axioms Sounio.OctonionGraph.balanced_norm_equal
#print axioms Sounio.OctonionGraph.associator_nonzero_witness
#print axioms Sounio.OctonionGraph.associator_witness_norm_equal
#print axioms Sounio.SCTriadIntegrity.f64_shift_no_i64_overflow
#print axioms Sounio.SCTriadIntegrity.f64_three_limb_split_exact
#print axioms Sounio.SCTriadIntegrity.kulisch72_no_i64_overflow_2p32
#print axioms Sounio.SCTriadIntegrity.kulisch72_merge_comm
#print axioms Sounio.SCTriadIntegrity.kulisch72_merge_assoc
#print axioms Sounio.SCTriadIntegrity.kulisch72_merge_val_hom
#print axioms Sounio.SCTriadIntegrity.kulisch72_tree_partition_invariance
#print axioms Sounio.SCTriadIntegrity.epistemic_fail_closed_gate_rejects_nonfinite
#print axioms Sounio.SCTriadIntegrity.cd_norm_mult_0
#print axioms Sounio.SCTriadIntegrity.cd_norm_mult_1
#print axioms Sounio.SCTriadIntegrity.cd_norm_mult_2
#print axioms Sounio.SCTriadIntegrity.cd_norm_mult_3
#print axioms Sounio.SCTriadIntegrity.cdEmbedAdd_mul
#print axioms Sounio.SCTriadIntegrity.cdEmbedAdd_normSq
#print axioms Sounio.SCTriadIntegrity.sedenion_zd_u4_v4_annihilates
#print axioms Sounio.SCTriadIntegrity.hurwitz_degen_cd_norm_mult_iff
#print axioms Sounio.SCTriadIntegrity.sedenion_moufang_middle_counterexample
#print axioms Sounio.SCTriadIntegrity.tmr_bitvote_masks_single_replica_burst
#print axioms Sounio.SCTriadIntegrity.tmr_bitvote_masks_disjoint_three_replica_upsets
#print axioms Sounio.SCTriadIntegrity.tmr_bitvote_strictly_stronger_than_wordvote
#print axioms Sounio.SCTriadIntegrity.cse_collapse_causes_100pct_single_upset_sdc
#print axioms Sounio.SCTriadIntegrity.unmasked_post_voter_upset_corrupts

-- ADR-048: 144-limb Kulisch dot-product superaccumulator & Audited Syndrome TMR (0 custom axioms).
#print axioms Sounio.SCZeroAxiomDotSyndrome.mant53_four_chunk15_split_exact
#print axioms Sounio.SCZeroAxiomDotSyndrome.prod106_four_limb30_exact
#print axioms Sounio.SCZeroAxiomDotSyndrome.dot_five_limb_shift_exact
#print axioms Sounio.SCZeroAxiomDotSyndrome.dot_limb_index_in_bounds
#print axioms Sounio.SCZeroAxiomDotSyndrome.f64_dot_five_limb_split_exact
#print axioms Sounio.SCZeroAxiomDotSyndrome.kulisch144_no_i64_overflow_2p32
#print axioms Sounio.SCZeroAxiomDotSyndrome.kulisch144_merge_comm
#print axioms Sounio.SCZeroAxiomDotSyndrome.kulisch144_merge_assoc
#print axioms Sounio.SCZeroAxiomDotSyndrome.kulisch144_merge_val_hom
#print axioms Sounio.SCZeroAxiomDotSyndrome.kulisch144_dot_tree_invariance
#print axioms Sounio.SCZeroAxiomDotSyndrome.tmr_clean_status_zero
#print axioms Sounio.SCZeroAxiomDotSyndrome.tmr_single_fault_masked_and_flagged
#print axioms Sounio.SCZeroAxiomDotSyndrome.tmr_double_distinct_fault_detected_status_two
#print axioms Sounio.SCZeroAxiomDotSyndrome.tmr_double_colliding_fault_impossibility

-- ADR-049: Epistemic Silicon Triad (Radix-2^32 Kulisch136 + Unified 3-Lane TMR -> Knowledge<f64> + O(1) Counterfactual + Translation Certs, 0 axioms, 0 native_decide).
#print axioms Sounio.SCEpistemicSiliconTriad.twos_comp_floor_div_pow32
#print axioms Sounio.SCEpistemicSiliconTriad.twos_comp_mod_pow32_bounds
#print axioms Sounio.SCEpistemicSiliconTriad.mantissa53_mul_split32_exact
#print axioms Sounio.SCEpistemicSiliconTriad.shifted_prod_fits_5_limbs_and_136_span
#print axioms Sounio.SCEpistemicSiliconTriad.five_consecutive_mod8_pairwise_distinct
#print axioms Sounio.SCEpistemicSiliconTriad.quad_phase_fold_eq_total
#print axioms Sounio.SCEpistemicSiliconTriad.quad_phase_rec_mii_one
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_clean_iff_status_zero
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_single_lane_burst_recovers_exact
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_same_limb_double_fault_refused
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_cross_limb_two_lane_fault_refused
#print axioms Sounio.SCEpistemicSiliconTriad.epistemic_knowledge_lift_sound
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_unadd_left_inv
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_add_right_inv
#print axioms Sounio.SCEpistemicSiliconTriad.kulisch136_600_orders_subnormal_counterfactual
#print axioms Sounio.SCEpistemicSiliconTriad.translation_cert_obligations_sound

-- ADR-050: Pure-Kernel Lean 4 TCB (`0` custom axioms, `0` sorry, `0` native_decide).
#print axioms Sounio.SCPureKernelTCB.ofRank_tcbRank
#print axioms Sounio.SCPureKernelTCB.tcbJoin_comm
#print axioms Sounio.SCPureKernelTCB.tcbJoin_assoc
#print axioms Sounio.SCPureKernelTCB.tcbJoin_idem
#print axioms Sounio.SCPureKernelTCB.tcbJoin_pureKernel_left
#print axioms Sounio.SCPureKernelTCB.tcb_transitive_taint
#print axioms Sounio.SCPureKernelTCB.pureKernelFootprintGate_sound_complete
#print axioms Sounio.SCPureKernelTCB.pureKernelFootprintGate_rejects_nonstandard
#print axioms Sounio.SCPureKernelTCB.monomial_double_sum_collapse
#print axioms Sounio.SCPureKernelTCB.monomial_associator_closed_form
#print axioms Sounio.SCPureKernelTCB.ieee64_qnan_bypasses_negated_gt
#print axioms Sounio.SCPureKernelTCB.ieee64_fail_closed_gate_rejects_nonfinite
#print axioms Sounio.SCPureKernelTCB.ieee64_fail_closed_gate_iff

-- ADR-053: Hardware-Syndrome Selective Epistemic Conditioning (`α + γ + Silício`, `0` custom axioms, `0` sorry, `0` native_decide).
#print axioms Sounio.SCSyndromeSelectiveEpistemic.syndrome_join_assoc_comm_idem
#print axioms Sounio.SCSyndromeSelectiveEpistemic.syndrome_join_clean_iff
#print axioms Sounio.SCSyndromeSelectiveEpistemic.syndrome_join_split_brain_monotone
#print axioms Sounio.SCSyndromeSelectiveEpistemic.merge_syndrome_homomorphism
#print axioms Sounio.SCSyndromeSelectiveEpistemic.seu_selection_shifts_zero_mean_error
#print axioms Sounio.SCSyndromeSelectiveEpistemic.syndrome_conditioning_enclosure_sound
#print axioms Sounio.SCSyndromeSelectiveEpistemic.e441_rejects_unconditioned_seu
#print axioms Sounio.SCSyndromeSelectiveEpistemic.e442_rejects_status0_censoring
#print axioms Sounio.SCSyndromeSelectiveEpistemic.e443_rejects_split_brain_extraction
#print axioms Sounio.SCSyndromeSelectiveEpistemic.e444_rejects_unsynced_merge
#print axioms Sounio.SCSyndromeSelectiveEpistemic.split_brain_fail_closed_preserved
#print axioms Sounio.SCSyndromeSelectiveEpistemic.e441_e444_type_soundness
#print axioms Sounio.SCSyndromeSelectiveEpistemic.conditional_vote_correct
#print axioms Sounio.SCSyndromeSelectiveEpistemic.corrected_vote_evidence_sound
#print axioms Sounio.SCSyndromeSelectiveEpistemic.correlated_majority_counterexample
#print axioms Sounio.SCSyndromeSelectiveEpistemic.conditioned_43_43_42
#print axioms SCCore.Generic.precise_require
#print axioms SCCore.Generic.precise_subst_require
#print axioms SCCore.Generic.allPrecise_subst
#print axioms SCCore.Generic.setBelow_mem
#print axioms SCCore.Generic.widen_preserves
#print axioms SCCore.Generic.contract_view_sound
#print axioms SCCore.Generic.injected_K_refused
#print axioms SCCore.Generic.bindArgs_closing
#print axioms SCCore.Generic.application_closing
#print axioms SCCore.Generic.erase_hasTy
#print axioms SCCore.Generic.lift_hasTy
#print axioms SCCore.Generic.erase_lift
#print axioms SCCore.Generic.export_preserves
#print axioms SCCore.Generic.safe_bind
#print axioms SCCore.Generic.goodEnv_cons
#print axioms SCCore.Generic.instance_sound
#print axioms SCCore.Generic.frozen_contract_sound
#print axioms SCCore.Generic.impl_noK_refused
#print axioms SCCore.Generic.impl_preservesNoK_refused
#print axioms SCCore.Generic.opaque_refused_at_require
#print axioms SCCore.Generic.safe_never_core_error
#print axioms SCCore.Generic.certify_code
#print axioms SCCore.Generic.sc_sound
#print axioms SCCore.Generic.require_never_imprecise
#print axioms SCCore.Generic.requireExact_never_imprecise
#print axioms SCCore.Generic.consistent_never_conflict
#print axioms SCCore.Generic.sc_sound_of_guard_success
#print axioms SCCore.Generic.residual_trunc_counterexample
#print axioms SCCore.Generic.impl_conditional_top_refused
#print axioms SCCore.Generic.certified_run_safe
#print axioms SCCore.Generic.bind_truncation_iff
#print axioms SCCore.Generic.eval_truncation_iff

-- Year-2 Wave-2 Pillar V: Executable Convergence Detector (pure kernel).
#print axioms SCConvergenceDetector.sameOrbit_refl
#print axioms SCConvergenceDetector.sameOrbit_symm
#print axioms SCConvergenceDetector.sameOrbit_trans
#print axioms SCConvergenceDetector.sameOrbit_equivalence
#print axioms SCConvergenceDetector.invariant_eq_of_sameOrbit
#print axioms SCConvergenceDetector.invariant_mismatch_falsifies_orbit
#print axioms SCConvergenceDetector.blindCollision_capped_at_hypothesis
#print axioms SCConvergenceDetector.promote_blocks_llm
#print axioms SCConvergenceDetector.promote_blocks_missing_witness
#print axioms SCConvergenceDetector.promote_witnessed_iff_prover
#print axioms SCConvergenceDetector.promote_sound_and_blocks_llm
#print axioms SCConvergenceDetector.zdPairPred_level4_eq_crown
#print axioms SCConvergenceDetector.crown7_zd_edge_count
#print axioms SCConvergenceDetector.crown7_vertex8_isolated
#print axioms SCConvergenceDetector.crown7_active_vertices_regular6
#print axioms SCConvergenceDetector.crown7_triangles_zero
#print axioms SCConvergenceDetector.crown7_four_cycles_210
#print axioms SCConvergenceDetector.sabotage_edge_count_drops
#print axioms SCConvergenceDetector.sabotage_refutes_orbit
#print axioms SCConvergenceDetector.swapSide_involution
#print axioms SCConvergenceDetector.swapSide_preserves_crown
#print axioms SCConvergenceDetector.level5_triangle_witness_2_11_26
#print axioms SCConvergenceDetector.octonion_e1_e2_e4_not_associative
#print axioms SCConvergenceDetector.octonion_left_alternative_basis
#print axioms SCConvergenceDetector.octonion_right_alternative_basis
#print axioms SCConvergenceDetector.crown7_zd_design_invariants

-- Year-2 Wave-2 Pillar VI: XorConvolution + Zero of Encounter (pure kernel).
#print axioms SCXorZeroEncounter.xor_partner_involutive
#print axioms SCXorZeroEncounter.xor_reindex_iff
#print axioms SCXorZeroEncounter.cdSigma_bits1_group_two_cocycle
#print axioms SCXorZeroEncounter.cdSigma_bits2_group_two_cocycle
#print axioms SCXorZeroEncounter.cdSigma_bits2_leftSquare
#print axioms SCXorZeroEncounter.cdSigma_bits3_leftSquare
#print axioms SCXorZeroEncounter.cdSigma_bits3_counterexample_1_2_4
#print axioms SCXorZeroEncounter.cdSigma_bits3_leftSquare_not_two_cocycle
#print axioms SCXorZeroEncounter.cdSigma_bits4_leftSquare_not_two_cocycle
#print axioms SCXorZeroEncounter.cdSigma_bits4_sedenion_zd_encounter
#print axioms SCXorZeroEncounter.zeroKind_flag_injective
#print axioms SCXorZeroEncounter.same_surface_distinct_provenance
#print axioms SCXorZeroEncounter.dischargeZero_refuses_zero_reason
#print axioms SCXorZeroEncounter.dischargeZero_preserves_flag

-- Year-2 Wave-2 Pillar VII: Generic PathKnowledge & Epistemic Fermentation (pure kernel).
#print axioms SCEpistemicFermentation.join_comm
#print axioms SCEpistemicFermentation.join_assoc
#print axioms SCEpistemicFermentation.join_idem
#print axioms SCEpistemicFermentation.no_fermentation_upgrading
#print axioms SCEpistemicFermentation.same_surface_distinct_admissibility
#print axioms SCEpistemicFermentation.dischargePath_sound_complete
#print axioms SCEpistemicFermentation.dischargePath_preserves_source
#print axioms SCEpistemicFermentation.verifySeal_iff_eq
#print axioms SCEpistemicFermentation.tampered_seal_rejected

-- Year-2 Wave-2 Pillar VIII: Spark Pair Arbiter Mutual Exclusion (pure kernel).
#print axioms SCSparkPairArbiter.material_mutual_exclusion
#print axioms SCSparkPairArbiter.transient_and_recovery_grant_nothing
#print axioms SCSparkPairArbiter.fencing_epoch_monotone
#print axioms SCSparkPairArbiter.stale_epoch_or_ambiguous_forces_recovery
#print axioms SCSparkPairArbiter.lease_expiry_never_resumes_slurm
#print axioms SCSparkPairArbiter.asymmetric_spark_pair_refuses_k8s_tp2
#print axioms SCSparkPairArbiter.no_silent_tp1_fallback
#print axioms SCSparkPairArbiter.k8sReserving_refuses_tp1_and_asymmetric
#print axioms SCSparkPairArbiter.slurmOwned_invalid_authority_forces_recovery
#print axioms SCSparkPairArbiter.recovery_exit_requires_newer_epoch
