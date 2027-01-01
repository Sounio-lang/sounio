/-
Axiom report for the headline theorems of the `formal/lean4/` package.

Not a library root: it is run by `scripts/ci/lean_axiom_report.sh` in the CI
`lean-proofs` job (after `lake build`, via `lake env lean AxiomReport.lean`),
so the job log carries the real `#print axioms` output. formal/AXIOM_INVENTORY.md
points here instead of restating a result it cannot regenerate.
-/
import SounioHydrogenPbox
import SounioGradedModal
import Det.Binary32
import Det.Binary32Exact
import Det.Binary32Round
import Det.Binary32Nearest
import Det.Binary32Thresholds
import Det.Binary32Correct
import Det.Gfx1201
import Det.Binary32DivSqrt
import Det.Binary32DivSqrtNearest
import SounioForceFieldComplex
import SounioModulePrivacy
import SounioPrivateOperands
import SounioPrivateExecution
import SounioRawCallStack
import SounioExportPermissions
import SounioHeapWT
import SounioModuleWTReview
import CpuBufRegions
import RegionCertificates
import SounioImpossibilityChain
import SounioErdos90UnitSpectrum
import SounioIEEE754Spec
import SounioFloatInstance
import SounioPBoxSemantics
import SounioTacrolimusDDI

-- Hydrogen p-box: monotone event equivalence (no independence assumption).
#print axioms Sounio.HydrogenPbox.monotone_event_equiv

-- EGC graded soundness.
#print axioms SounioGradedModal.egc_graded_soundness

-- Bit-level binary32 model (RNE, DAZ, FTZ, canonical NaN) behind f32@Det.
#print axioms Det.Binary32.pack_unpack
#print axioms Det.Binary32.unpack_pack
#print axioms Det.Binary32.rne_spec
#print axioms Det.Binary32.rne_tie_even
#print axioms Det.Binary32.rne_nearest
#print axioms Det.Binary32.add_comm
#print axioms Det.Binary32.mul_comm
#print axioms Det.Binary32.fma_comm_ab
#print axioms Det.Binary32.roundV_decode_normal
#print axioms Det.Binary32.det_agree_binary32
#print axioms Det.Binary32.sumV_exact
#print axioms Det.Binary32.prodV_exact
#print axioms Det.Binary32.fma_operand_exact
#print axioms Det.Binary32.roundFin_small
#print axioms Det.Binary32.roundFin_large
#print axioms Det.Binary32.roundFin_large_rne
#print axioms Det.Binary32.rne_scale
#print axioms Det.Binary32.roundFin_nearest_binary32
#print axioms Det.Binary32.roundFin_overflow
#print axioms Det.Binary32.roundFin_after_ftz
#print axioms Det.Binary32.roundFin_after_normal
#print axioms Det.Binary32.roundFin_before_ftz
#print axioms Det.Binary32.round_nearest_signed
#print axioms Det.Binary32.roundFin_after_zero_iff
#print axioms Det.Binary32.after_outcome
#print axioms Det.Binary32.decode_negBits
#print axioms Det.Binary32.add_after_rounding
#print axioms Det.Binary32.sub_after_rounding
#print axioms Det.Binary32.mul_after_rounding
#print axioms Det.Binary32.fma_after_rounding
#print axioms Det.Gfx1201.decode_encode
#print axioms Det.Gfx1201.disassemble_assemble
#print axioms Det.Gfx1201.witness_words
#print axioms Det.Gfx1201.oracle_corpus_words
#print axioms Det.Gfx1201.oracle_corpus_wf
#print axioms Det.Gfx1201.encode_injective
-- div / sqrt by integer digit recurrence: round-to-odd collapse to RNE (Det.Binary32DivSqrt).
#print axioms Det.Binary32.ro_div_nearest
#print axioms Det.Binary32.ro_div_tie
#print axioms Det.Binary32.ro_sqrt_nearest
#print axioms Det.Binary32.ro_sqrt_tie
#print axioms Det.Binary32.divSig_window
#print axioms Det.Binary32.sqrtSig_window
#print axioms Det.Binary32.round_pos_ge_two
#print axioms Det.Binary32.sqrt_eq_of_bounds
-- div / sqrt nearest across binades and ties to even (Det.Binary32DivSqrtNearest).
#print axioms Det.Binary32.div_rn_nearest
#print axioms Det.Binary32.div_rn_tie
#print axioms Det.Binary32.sqrt_rn_nearest
#print axioms Det.Binary32.sqrt_rn_tie
#print axioms Det.Gfx1201.valu_refSem

-- N-14 step 1: the declared force-field complex and system_covering.
#print axioms Sounio.ForceFieldComplex.covering_sound
#print axioms Sounio.ForceFieldComplex.covering_complete
#print axioms Sounio.ForceFieldComplex.covering_none_iff
#print axioms Sounio.ForceFieldComplex.covering_refuses_negative
#print axioms Sounio.ForceFieldComplex.no_join
#print axioms Sounio.ForceFieldComplex.pairwise_faces_are_faces
#print axioms Sounio.ForceFieldComplex.cite_first_on_intersection

-- N-14: SounioModulePrivacy
#print axioms Sounio.ModulePrivacy.listed_rules_allow_unhandled_entry
#print axioms Sounio.ModulePrivacy.issued_read_of_covered_operands
#print axioms Sounio.ModulePrivacy.outside_p12_needs_raw
#print axioms Sounio.ModulePrivacy.handled_p12_fails_h2
#print axioms Sounio.ModulePrivacy.parameter_read_fails_discharge
#print axioms Sounio.ModulePrivacy.raw_entry_reaches_forged
#print axioms Sounio.ModulePrivacy.pure_step
#print axioms Sounio.ModulePrivacy.pure_entry_issued
#print axioms Sounio.ModulePrivacy.pure_entry_system_face
#print axioms Sounio.ModulePrivacy.uniform_read_iff_untainted
#print axioms Sounio.ModulePrivacy.checked_index_exits
#print axioms Sounio.ModulePrivacy.checked_write_frames_other_cells
#print axioms Sounio.ModulePrivacy.neighboring_index_witness
#print axioms Sounio.ModulePrivacy.foreign_private_refused

-- N-14: SounioPrivateOperands
#print axioms Sounio.ModulePrivacy.Revision2.local_cpuBuf
#print axioms Sounio.ModulePrivacy.Revision2.local_ck_ptr_before_after
#print axioms Sounio.ModulePrivacy.Revision2.transport_origin
#print axioms Sounio.ModulePrivacy.Revision2.d1pp_sound
#print axioms Sounio.ModulePrivacy.Revision2.operands_and_heap_issued
#print axioms Sounio.ModulePrivacy.Revision2.public_payload_counterexample
#print axioms Sounio.ModulePrivacy.Revision2.public_update_reachable
#print axioms Sounio.ModulePrivacy.Revision2.pointer_sources_closed
#print axioms Sounio.ModulePrivacy.Revision2.additional_pointer_roots

-- N-14: SounioPrivateExecution
#print axioms Sounio.ModulePrivacy.Revision2.Execution.empty_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.record_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.write_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.pure_read_coverage
#print axioms Sounio.ModulePrivacy.Revision2.Execution.step_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.execution_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.d1pp_execution_sound
#print axioms Sounio.ModulePrivacy.Revision2.Execution.typed_fresh_requires_h2
#print axioms Sounio.ModulePrivacy.Revision2.Execution.issued_local_roundtrip
#print axioms Sounio.ModulePrivacy.Revision2.Execution.reachable_place_pointer
#print axioms Sounio.ModulePrivacy.Revision2.Execution.reachable_null_pointer
#print axioms Sounio.ModulePrivacy.Revision2.Execution.original_roots_incomplete
#print axioms Sounio.ModulePrivacy.Revision2.Execution.ptr_step_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.prun_consistent
#print axioms Sounio.ModulePrivacy.Revision2.Execution.reachable_pointer_sources

-- N-14: SounioRawCallStack
#print axioms Sounio.ModulePrivacy.Calls.checked_match
#print axioms Sounio.ModulePrivacy.Calls.put_ok
#print axioms Sounio.ModulePrivacy.Calls.resolved_data
#print axioms Sounio.ModulePrivacy.Calls.decode_ok
#print axioms Sounio.ModulePrivacy.Calls.ptr_at_ok
#print axioms Sounio.ModulePrivacy.Calls.param_ok
#print axioms Sounio.ModulePrivacy.Calls.local_preserves
#print axioms Sounio.ModulePrivacy.Calls.stack_cons
#print axioms Sounio.ModulePrivacy.Calls.step_preserves
#print axioms Sounio.ModulePrivacy.Calls.emptyOK
#print axioms Sounio.ModulePrivacy.Calls.enter_ok
#print axioms Sounio.ModulePrivacy.Calls.shared_issued
#print axioms Sounio.ModulePrivacy.Calls.t1_issued_only
#print axioms Sounio.ModulePrivacy.Calls.t5_d1pp_sound
#print axioms Sounio.ModulePrivacy.Calls.t6_reachable_sources
#print axioms Sounio.ModulePrivacy.Calls.iterate_reaches
#print axioms Sounio.ModulePrivacy.Calls.boundary_run
#print axioms Sounio.ModulePrivacy.Calls.boundary_forged_reachable
#print axioms Sounio.ModulePrivacy.Calls.boundary_all_other_checks
#print axioms Sounio.ModulePrivacy.Calls.mismatched_decode_is_forged
#print axioms Sounio.ModulePrivacy.Calls.h2_excludes_mismatched_load
#print axioms Sounio.ModulePrivacy.Calls.null_load_store_fault
#print axioms Sounio.ModulePrivacy.Calls.enumerate
#print axioms Sounio.ModulePrivacy.Calls.pointer_sources_across_calls
#print axioms Sounio.ModulePrivacy.Calls.borrowed_pointer_returns
#print axioms Sounio.ModulePrivacy.Calls.public_bound_forge_conflicts_h2

-- N-14 export and alias correction.
#print axioms Sounio.ModulePrivacy.Calls.Exports.one_cell_valid
#print axioms Sounio.ModulePrivacy.Calls.Exports.first_bad_export_rejected
#print axioms Sounio.ModulePrivacy.Calls.Exports.alias_export_first_valid
#print axioms Sounio.ModulePrivacy.Calls.Exports.alias_export_return_valid
#print axioms Sounio.ModulePrivacy.Calls.Exports.alias_invalidates_handoff
#print axioms Sounio.ModulePrivacy.Calls.Exports.local_heap_exact
#print axioms Sounio.ModulePrivacy.Calls.Exports.step_heap_exact
#print axioms Sounio.ModulePrivacy.Calls.Exports.mutation_preserves_ledger
#print axioms Sounio.ModulePrivacy.Calls.Exports.write_condition_exact
#print axioms Sounio.ModulePrivacy.Calls.Exports.recovered_match
#print axioms Sounio.ModulePrivacy.Calls.Exports.extend_cert
#print axioms Sounio.ModulePrivacy.Calls.Exports.empty_ptr_cert
#print axioms Sounio.ModulePrivacy.Calls.Exports.untyped_ptr_cert
#print axioms Sounio.ModulePrivacy.Calls.Exports.param_cert
#print axioms Sounio.ModulePrivacy.Calls.Exports.shift_cert
#print axioms Sounio.ModulePrivacy.Calls.Exports.no_client_raw
#print axioms Sounio.ModulePrivacy.Calls.Exports.local_client_cert
#print axioms Sounio.ModulePrivacy.Calls.Exports.saved_cons
#print axioms Sounio.ModulePrivacy.Calls.Exports.extend_saved
#print axioms Sounio.ModulePrivacy.Calls.Exports.tracked_step
#print axioms Sounio.ModulePrivacy.Calls.Exports.account_reach
#print axioms Sounio.ModulePrivacy.Calls.Exports.forget_ledger
#print axioms Sounio.ModulePrivacy.Calls.Exports.initial_tracked
#print axioms Sounio.ModulePrivacy.Calls.Exports.live_grants
#print axioms Sounio.ModulePrivacy.Calls.Exports.boundary_from_exports
#print axioms Sounio.ModulePrivacy.Calls.Exports.issued_with_export_correction
#print axioms Sounio.ModulePrivacy.Calls.Exports.alias_writer_rejected
#print axioms Sounio.ModulePrivacy.Calls.Exports.dropping_grant_leaves_saved_alias
#print axioms Sounio.ModulePrivacy.Calls.Exports.alias_only_two_exports
#print axioms Sounio.ModulePrivacy.Calls.Exports.alias_other_checks
#print axioms Sounio.ModulePrivacy.Calls.Exports.same_tag_alias_write_allowed

-- N-14 option A: lifetime and heap type preservation.
#print axioms Sounio.ModulePrivacy.Calls.WT.lift_at
#print axioms Sounio.ModulePrivacy.Calls.WT.lift_reg
#print axioms Sounio.ModulePrivacy.Calls.WT.fresh_extends
#print axioms Sounio.ModulePrivacy.Calls.WT.overwrite_extends
#print axioms Sounio.ModulePrivacy.Calls.WT.whole_value_write
#print axioms Sounio.ModulePrivacy.Calls.WT.assign_ptr
#print axioms Sounio.ModulePrivacy.Calls.WT.parameter_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.untrusted_local
#print axioms Sounio.ModulePrivacy.Calls.WT.wt_step
#print axioms Sounio.ModulePrivacy.Calls.WT.wt_supplies_read
#print axioms Sounio.ModulePrivacy.Calls.WT.arbitrary_fresh_aliases_fail
#print axioms Sounio.ModulePrivacy.Calls.WT.initialize_reserved
#print axioms Sounio.ModulePrivacy.Calls.WT.four_step_stale_read
#print axioms Sounio.ModulePrivacy.Calls.WT.trusted_cast_fails_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.resolved_shadow
#print axioms Sounio.ModulePrivacy.Calls.WT.local_shadow
#print axioms Sounio.ModulePrivacy.Calls.WT.step_shadow
#print axioms Sounio.ModulePrivacy.Calls.WT.stale_has_live_saved_alias
#print axioms Sounio.ModulePrivacy.Calls.WT.dispatch_stack
#print axioms Sounio.ModulePrivacy.Calls.WT.next_stack_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.observe_saved
#print axioms Sounio.ModulePrivacy.Calls.WT.release_preserves
#print axioms Sounio.ModulePrivacy.Calls.WT.choose_vacant
#print axioms Sounio.ModulePrivacy.Calls.WT.allocated_nonzero
#print axioms Sounio.ModulePrivacy.Calls.WT.moving_preserves
#print axioms Sounio.ModulePrivacy.Calls.WT.kept_preserves
#print axioms Sounio.ModulePrivacy.Calls.WT.allocation_preserves
#print axioms Sounio.ModulePrivacy.Calls.WT.first_write_preserves
#print axioms Sounio.ModulePrivacy.Calls.WT.dispatch_has_command
#print axioms Sounio.ModulePrivacy.Calls.WT.lifetime_gate_excludes_untrusted
#print axioms Sounio.ModulePrivacy.Calls.WT.prim_keeps_stack
#print axioms Sounio.ModulePrivacy.Calls.WT.estep_untrusted
#print axioms Sounio.ModulePrivacy.Calls.WT.set_option_ok
#print axioms Sounio.ModulePrivacy.Calls.WT.allocate_origin
#print axioms Sounio.ModulePrivacy.Calls.WT.prim_origin
#print axioms Sounio.ModulePrivacy.Calls.WT.protected_primitive_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.live_supplies_read
#print axioms Sounio.ModulePrivacy.Calls.WT.estep_origin
#print axioms Sounio.ModulePrivacy.Calls.WT.empty_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.issued_under_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.t1a_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.t5_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.protected_lifetime_step
#print axioms Sounio.ModulePrivacy.Calls.WT.stale_release_refused_by_gate
#print axioms Sounio.ModulePrivacy.Calls.WT.numeric_bound_alone_insufficient
#print axioms Sounio.ModulePrivacy.Calls.WT.protected_realloc_execution
#print axioms Sounio.ModulePrivacy.Calls.WT.safe_move_no_alias

#print axioms Sounio.ModulePrivacy.Calls.local_preserves_tags
#print axioms Sounio.ModulePrivacy.Calls.step_preserves_tags
#print axioms Sounio.ModulePrivacy.Calls.WT.estep_origin_tags
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.drop_checks
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.issued_without_discharge
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.t1a_wt_nodischarge
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.t5_wt_nodischarge
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.trustedWT_iff_modules
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.wt_iff_all_views
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.moduleWT_of_owner_and_frame
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.mrun_reaches
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.before_cast_wt
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.foreign_projection_witness
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.only_raw_at_cast
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.constant_clear_both
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.caller_input_d1double_clear
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.caller_input_d1prime_rejects
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.d1double_module_claim_fails
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.d1prime_module_claim_fails
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.caller_word_store_rejected
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.formation_of_extent
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.formation_public_of_extent
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.extent_is_ghost
#print axioms Sounio.ModulePrivacy.Calls.WT.Review2.reachable_bound_without_extent

-- Founder decision 10. Audit every explicitly named declaration of the region model.

-- FirstClassRegions
#print axioms Sounio.ModulePrivacy.Regions.Ty
#print axioms Sounio.ModulePrivacy.Regions.Shape
#print axioms Sounio.ModulePrivacy.Regions.Cert
#print axioms Sounio.ModulePrivacy.Regions.Cert.addr
#print axioms Sounio.ModulePrivacy.Regions.Cert.advance
#print axioms Sounio.ModulePrivacy.Regions.Val
#print axioms Sounio.ModulePrivacy.Regions.Val.tag
#print axioms Sounio.ModulePrivacy.Regions.Val.certs
#print axioms Sounio.ModulePrivacy.Regions.Issued
#print axioms Sounio.ModulePrivacy.Regions.Block
#print axioms Sounio.ModulePrivacy.Regions.Entry
#print axioms Sounio.ModulePrivacy.Regions.Heap
#print axioms Sounio.ModulePrivacy.Regions.put
#print axioms Sounio.ModulePrivacy.Regions.Valid
#print axioms Sounio.ModulePrivacy.Regions.Signature
#print axioms Sounio.ModulePrivacy.Regions.signature
#print axioms Sounio.ModulePrivacy.Regions.Certifies
#print axioms Sounio.ModulePrivacy.Regions.certifies_iff
#print axioms Sounio.ModulePrivacy.Regions.VWT
#print axioms Sounio.ModulePrivacy.Regions.All
#print axioms Sounio.ModulePrivacy.Regions.Cells
#print axioms Sounio.ModulePrivacy.Regions.Frame
#print axioms Sounio.ModulePrivacy.Regions.State
#print axioms Sounio.ModulePrivacy.Regions.Roots
#print axioms Sounio.ModulePrivacy.Regions.WT
#print axioms Sounio.ModulePrivacy.Regions.Origins
#print axioms Sounio.ModulePrivacy.Regions.initial
#print axioms Sounio.ModulePrivacy.Regions.lookup
#print axioms Sounio.ModulePrivacy.Regions.Formation
#print axioms Sounio.ModulePrivacy.Regions.valid_ptr
#print axioms Sounio.ModulePrivacy.Regions.valid_slot
#print axioms Sounio.ModulePrivacy.Regions.word_wt
#print axioms Sounio.ModulePrivacy.Regions.formation
#print axioms Sounio.ModulePrivacy.Regions.load_property
#print axioms Sounio.ModulePrivacy.Regions.advance_valid
#print axioms Sounio.ModulePrivacy.Regions.Op
#print axioms Sounio.ModulePrivacy.Regions.Local
#print axioms Sounio.ModulePrivacy.Regions.OperandRule
#print axioms Sounio.ModulePrivacy.Regions.Operands
#print axioms Sounio.ModulePrivacy.Regions.rawOp
#print axioms Sounio.ModulePrivacy.Regions.Policy
#print axioms Sounio.ModulePrivacy.Regions.Gate
#print axioms Sounio.ModulePrivacy.Regions.DisjointRange
#print axioms Sounio.ModulePrivacy.Regions.VacantRange
#print axioms Sounio.ModulePrivacy.Regions.Avoid
#print axioms Sounio.ModulePrivacy.Regions.NoLiveAlias
#print axioms Sounio.ModulePrivacy.Regions.resize
#print axioms Sounio.ModulePrivacy.Regions.Step
#print axioms Sounio.ModulePrivacy.Regions.all_cons
#print axioms Sounio.ModulePrivacy.Regions.all_nil
#print axioms Sounio.ModulePrivacy.Regions.local_wt
#print axioms Sounio.ModulePrivacy.Regions.local_origin
#print axioms Sounio.ModulePrivacy.Regions.lift_value
#print axioms Sounio.ModulePrivacy.Regions.valid_put
#print axioms Sounio.ModulePrivacy.Regions.valid_fresh
#print axioms Sounio.ModulePrivacy.Regions.valid_overwrite
#print axioms Sounio.ModulePrivacy.Regions.live_put
#print axioms Sounio.ModulePrivacy.Regions.all_map_pred
#print axioms Sounio.ModulePrivacy.Regions.store_wt
#print axioms Sounio.ModulePrivacy.Regions.released
#print axioms Sounio.ModulePrivacy.Regions.erase_wt
#print axioms Sounio.ModulePrivacy.Regions.install_wt
#print axioms Sounio.ModulePrivacy.Regions.alloc_wt
#print axioms Sounio.ModulePrivacy.Regions.step_wt
#print axioms Sounio.ModulePrivacy.Regions.step_origins
#print axioms Sounio.ModulePrivacy.Regions.Run
#print axioms Sounio.ModulePrivacy.Regions.Checked
#print axioms Sounio.ModulePrivacy.Regions.TrustedWT
#print axioms Sounio.ModulePrivacy.Regions.fragment_trustedWT
#print axioms Sounio.ModulePrivacy.Regions.initial_ok
#print axioms Sounio.ModulePrivacy.Regions.preserve
#print axioms Sounio.ModulePrivacy.Regions.t1a
#print axioms Sounio.ModulePrivacy.Regions.t5
#print axioms Sounio.ModulePrivacy.Regions.reachable_formation
#print axioms Sounio.ModulePrivacy.Regions.store_load_certificate
#print axioms Sounio.ModulePrivacy.Regions.released_dead
#print axioms Sounio.ModulePrivacy.Regions.dead_stays_dead
#print axioms Sounio.ModulePrivacy.Regions.invalidated
#print axioms Sounio.ModulePrivacy.Regions.interior_alias_refused
#print axioms Sounio.ModulePrivacy.Regions.Creates
#print axioms Sounio.ModulePrivacy.Regions.stored_alias_refused
#print axioms Sounio.ModulePrivacy.Regions.live_predecessor
#print axioms Sounio.ModulePrivacy.Regions.allocation_history
#print axioms Sounio.ModulePrivacy.Regions.issued_region
#print axioms Sounio.ModulePrivacy.Regions.checked_run
#print axioms Sounio.ModulePrivacy.Regions.release_raw

-- RegionCertificates
#print axioms Sounio.ModulePrivacy.Regions.Slots
#print axioms Sounio.ModulePrivacy.Regions.asPtr
#print axioms Sounio.ModulePrivacy.Regions.slots
#print axioms Sounio.ModulePrivacy.Regions.slot_lookup
#print axioms Sounio.ModulePrivacy.Regions.transfer
#print axioms Sounio.ModulePrivacy.Regions.Derives
#print axioms Sounio.ModulePrivacy.Regions.local_transfer
#print axioms Sounio.ModulePrivacy.Regions.step_derives
#print axioms Sounio.ModulePrivacy.Regions.asPtr_eq
#print axioms Sounio.ModulePrivacy.Regions.local_output
#print axioms Sounio.ModulePrivacy.Regions.step_output
#print axioms Sounio.ModulePrivacy.Regions.derived_formation
#print axioms Sounio.ModulePrivacy.Regions.reachable_pointer_rule

-- CpuBufRegions
#print axioms Sounio.ModulePrivacy.Regions.local_deterministic
#print axioms Sounio.ModulePrivacy.Regions.step_deterministic
#print axioms Sounio.ModulePrivacy.Regions.checked_prefix
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.policy
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.dataShape
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.slotShape
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.dataPtr
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.slotPtr
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.dataBlock
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.lastPtr
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.slotBlock
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.dataHeap
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.beforeStore
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.heap
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.allocations
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.setup
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.ready
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.program
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.result
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.room_for_slot
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.checked_append
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.alloc_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.private_slot_round_trip
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.setup_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.get_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.reachable_reads
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.byte_index
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.pastEnd
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.unchecked_stuck
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.frameClient
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.frame_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.publicReady
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.public_accessor
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.public_rule
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.public_only_refused
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.public_bad_closed
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.public_certified
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.owned
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.owned_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.owned_no_alias
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.free_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.resized
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.realloc_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.resized_reads
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.region_lifetime_examples
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.aliased
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.alias_exec
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.alias_blocks_both
#print axioms Sounio.ModulePrivacy.Regions.Accessible
#print axioms Sounio.ModulePrivacy.Regions.accessible_issued
#print axioms Sounio.ModulePrivacy.Regions.Proc
#print axioms Sounio.ModulePrivacy.Regions.Image
#print axioms Sounio.ModulePrivacy.Regions.Control
#print axioms Sounio.ModulePrivacy.Regions.fetch
#print axioms Sounio.ModulePrivacy.Regions.decode
#print axioms Sounio.ModulePrivacy.Regions.CertProgram
#print axioms Sounio.ModulePrivacy.Regions.program_checked
#print axioms Sounio.ModulePrivacy.Regions.checked_program
#print axioms Sounio.ModulePrivacy.Regions.unchecked_run_preserves
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.imageWith
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.image
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.closed_program
#print axioms Sounio.ModulePrivacy.Regions.CpuBuf.closed_unchecked

-- ADR-047: Hurwitz-Degen constructive equivalence (0 custom axioms).
#print axioms hurwitz_nda_iff_lt4

-- ADR-048: Zero-axiom IEEE-754 BFloat64, BoundedOrderedCarrier, PBox, DDI, and Erdős unit-distance proofs.
#print axioms Sounio.Erdos90.PlanarGeo.two_unit_circles_at_most_two_intersections
#print axioms Sounio.Erdos90.planar_udg_K23_free
#print axioms Sounio.Erdos90.witness_not_planar_unit_distance
#print axioms Sounio.IEEE754.ofBits64_toBits64
#print axioms Sounio.IEEE754.BFloat64.toRat_le_iff_finite
#print axioms Sounio.IEEE754.BFloat64.mul_rne_bound
#print axioms Sounio.IEEE754.BFloat64.add_rne_bound
#print axioms Sounio.IEEE754.BFloat64.div_rne_bound
#print axioms Sounio.IEEE754.unsound_inf_mul_zero_counterexample
#print axioms Sounio.IEEE754.unsound_inf_add_neginf_counterexample
#print axioms Sounio.FloatInstance.BFloat64.le_trans_from_spec
#print axioms Sounio.FloatInstance.BFloat64.mul_le_mul_of_nonneg_right_bounded_from_spec
#print axioms Sounio.FloatInstance.BFloat64.add_le_add_right_bounded_from_spec
#print axioms Sounio.FloatInstance.vancomycin_cmin_frechet_enclosure_rat
#print axioms Sounio.FloatInstance.vancomycin_cmin_frechet_enclosure_bfloat64
#print axioms Sounio.PBoxSemantics.add_dominance_monotone_rat
#print axioms Sounio.TacrolimusDDI.fBoost_final_div_rel_bound
#print axioms Sounio.TacrolimusDDI.fBoostR_monotone_in_siro
#print axioms Sounio.TacrolimusDDI.fBoostR_le_rmax
#print axioms Sounio.TacrolimusDDI.mulBoostR_preserves_wf
#print axioms Sounio.TacrolimusDDI.combined_f_mult_widens_pbox_rat
#print axioms Sounio.TacrolimusDDI.fBoostB64_rne_not_monotone_counterexample
#print axioms Sounio.TacrolimusDDI.addB64_rne_collapses_width_counterexample
