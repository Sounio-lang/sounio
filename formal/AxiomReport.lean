/-
Axiom report for the headline theorems of the `formal/` package.

Not a library root: it is run by `scripts/ci/lean_axiom_report.sh` in the CI
`lean-proofs` job (`lake build <modules>` then `lake env lean AxiomReport.lean`),
so the job log carries the real `#print axioms` output. formal/AXIOM_INVENTORY.md
points here instead of restating a result it cannot regenerate.
-/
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

-- N-26 exact correlation factor model.
#print axioms Sounio.N26.t1_linear_propagation
#print axioms Sounio.N26.t1_sub_self
#print axioms Sounio.N26.t2_exact_collapse
#print axioms Sounio.N26.typed_scope_uniqueness
#print axioms Sounio.N26.t3a_may_disjoint
#print axioms Sounio.N26.t3b_runtime_disjoint
#print axioms Sounio.N26.t3c_refuses_without_reason
#print axioms Sounio.N26.t3c_accepts_declared
#print axioms Sounio.N26.t3c_accepts_may_disjoint
#print axioms Sounio.N26.t3c_accepts_runtime_disjoint
#print axioms Sounio.N26.t3c_none_iff
#print axioms Sounio.N26.W1
#print axioms Sounio.N26.W2_cross_patient
#print axioms Sounio.N26.W2_collapse_one
#print axioms Sounio.N26.W2_collapse_two
#print axioms Sounio.N26.W3_refused
#print axioms Sounio.N26.W3_asserted

-- N-26 three-level group model (decision 23, station 1).
#print axioms Sounio.N26.G1_var
#print axioms Sounio.N26.G1_cov
#print axioms Sounio.N26.rsum_singleton_mem
#print axioms Sounio.N26.cov_fold_singleton
#print axioms Sounio.N26.G2_move_up
#print axioms Sounio.N26.G2_fold_iff
#print axioms Sounio.N26.G2_explicit_counterexample
#print axioms Sounio.N26.G3_aggregation_after_close
#print axioms Sounio.N26.W5_within_patient_open
#print axioms Sounio.N26.W5_close_two_moves_up
#print axioms Sounio.N26.W5_fold_one_exact

-- N-26 T4 assertion-conditioned verdict certificates.
#print axioms Sounio.N26.reasonOf_none_iff
#print axioms Sounio.N26.reasonOf_may_iff
#print axioms Sounio.N26.reasonOf_runtime_iff
#print axioms Sounio.N26.reasonOf_declared_shape
#print axioms Sounio.N26.removeAssertion_mem_iff
#print axioms Sounio.N26.not_declared_removed
#print axioms Sounio.N26.reasonOf_restrict
#print axioms Sounio.N26.run_restrict
#print axioms Sounio.N26.run_used_subset
#print axioms Sounio.N26.reasonOf_declared_not_disjoint
#print axioms Sounio.N26.T4a_sufficiency
#print axioms Sounio.N26.T4b_no_padding
#print axioms Sounio.N26.run_none_of_refused_step
#print axioms Sounio.N26.T4c_dependence
#print axioms Sounio.N26.T4d_checker_sound
#print axioms Sounio.N26.T4d_checker_complete
#print axioms Sounio.N26.W4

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
