/-
Axiom report for the headline theorems of the bootstrap model built in CI.

Not a library root: it is run by `scripts/ci/lean_axiom_report.sh --bootstrap` in the
CI `bootstrap-proofs` job (`lake build <modules>` then `lake env lean
Bootstrap/AxiomReport.lean`), so the job log carries the real `#print axioms` output.
The heavier bootstrap theorems are audited by their own scripts on the lab cluster:
`bootstrap/model/seed_proofs.sh`, `sporos_stage1_proofs.sh`, `sporos_vm_proofs.sh`.
-/
import Bootstrap.SporosX1Comp
import Sporos.LabelsSound
import Sporos.ShadowSub

-- Sporos stage-1 checker (Root A decisions 31/34): accept direction from check_start.
-- (`stage1_oracle_exists_target`, `stage1_final_target`, and `stage1_final_exit2_target`
-- in `BootstrapSporosStage1` are built -j1 and axiom-checked by
-- `bootstrap/model/sporos_stage1_proofs.sh`, matching `BootstrapSeeds`.)
#print axioms SporosX1.checker_accepts_from_start

-- Sporos provenance labels (N-21, decision 21): the lower-bound labels that
-- `Labels.labelsOk` checks on bytecode are true of every value at every step of a run.
#print axioms Sporos.Labels.labels_sound
#print axioms Sporos.Labels.measured_sound

-- N-21 v3: `labels_sound` proved once over a skeleton discipline (`labels_sound_gen`),
-- with the provenance instance (`labels_sound_viaGen`, same statement as `labels_sound`).
#print axioms Sporos.Labels.linv_skel
#print axioms Sporos.Labels.inv_skel
#print axioms Sporos.Labels.labels_sound_gen
#print axioms Sporos.Labels.run_iter
#print axioms Sporos.Labels.labels_sound_viaGen

-- N-21 v3: data lineage as a shadow state (`StL := St × Shadow`); the labels are also
-- sound against the lineage (`labels_sound_lineage`, `measured_sound_lineage`).
#print axioms Sporos.Shadow.stepL_erase
#print axioms Sporos.Shadow.runL_erase
#print axioms Sporos.Shadow.stepL_next
#print axioms Sporos.Shadow.tfind_view
#print axioms Sporos.Shadow.tabShadow_tput
#print axioms Sporos.Shadow.tabShadow_tput_other
#print axioms Sporos.Shadow.tabShadow_tnew
#print axioms Sporos.Shadow.shape_shadowOf
#print axioms Sporos.Shadow.zipP_map
#print axioms Sporos.Shadow.viewFrames_key
#print axioms Sporos.Shadow.execPrim_view
#print axioms Sporos.Shadow.view_step
#print axioms Sporos.Shadow.shape_stepL
#print axioms Sporos.Shadow.dStep_eq
#print axioms Sporos.Shadow.viewFrames_frameKey
#print axioms Sporos.Shadow.pskel_view_shadowOf
#print axioms Sporos.Shadow.runL_iter
#print axioms Sporos.Shadow.disc_lineage
#print axioms Sporos.Shadow.labels_sound_lineage
#print axioms Sporos.Shadow.measured_sound_lineage

-- N-21 step 6: the lineage is contained in the provenance, slot by slot, at every step.
#print axioms Sporos.Shadow.execPrim_sub
#print axioms Sporos.Shadow.step_sub
#print axioms Sporos.Shadow.dsub_stepL
#print axioms Sporos.Shadow.lineage_sub_provenance
#print axioms Sporos.Shadow.lineage_sub_provenance_ds
