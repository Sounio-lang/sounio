import SCInformationInverse
import SCInformationPacked
import SCInformationAffine
import SCInformationRecovery
import SCInformationPipeline
set_option maxRecDepth 8192
-- root source SHA-256 b17f65cdbcca857d3775b45ba6164706b11c741e40339616e7ff3b227f2b3faa

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages start -> finish
-- scale -> save, undo (5 bits)
def input0 : List Sounio.SCInformationAffine.Term := [(.right .state 4), (.right .state 8)]
def saved0 : Tree := (.shr .arg 59)
def output0 : Tree := (.add (.shr (.mul (.lit 1) (.sub .arg (.lit 0))) 5) (.mul .tag (.lit 576460752303423488)))
theorem optimal0 : GlobalOptimal input0 saved0 output0 5 false :=
  certified_pipeline input0 saved0 output0 5 false 1 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal0
end

section
open Sounio Sounio.SCInformationPacked
-- scale -> put, get
def store0 (lo hi off tag : W) : W × W := (((lo &&& (((31 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (31 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((31 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (31 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load0 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (31 : W))
theorem writer0 : store0 = put 5 := rfl
theorem reader0 : load0 = SCInformationPacked.read 5 := rfl
theorem packed0 (lo hi off s x z : W) :
    let p := store0 lo hi off (SCInformationRecovery.run s 0 0 saved0)
    SCInformationRecovery.run (SCInformationPipeline.execute input0 s x) z (load0 p.1 p.2 off) output0 = s := by
  obtain ⟨fit, undo⟩ := optimal0.1 s x z
  dsimp only
  rw [writer0, reader0, recovery 5 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed0
end
