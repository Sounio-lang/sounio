import SCInformationInverse
import SCInformationPacked
import SCInformationAffine
import SCInformationRecovery
import SCInformationPipeline
set_option maxRecDepth 8192
-- root source SHA-256 57f375c704137e90ba27609c834fb8fcd924a1d0d7a11f790c612c98a04d7a44

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages start -> finish
-- scale -> save, undo (9 bits)
def input0 : List Sounio.SCInformationAffine.Term := [(.add (.left 3 .state) .side), (.add (.left 512 .state) (.lit 7))]
def saved0 : Tree := (.shr .arg 55)
def output0 : Tree := (.add (.shr (.mul (.lit 12297829382473034411) (.sub .arg (.add (.mul (.lit 512) .side) (.lit 7)))) 9) (.mul .tag (.lit 36028797018963968)))
theorem optimal0 : GlobalOptimal input0 saved0 output0 9 true :=
  certified_pipeline input0 saved0 output0 9 true 12297829382473034411 (by decide) rfl rfl (Or.inl rfl) rfl rfl
#print axioms optimal0
end

section
open Sounio Sounio.SCInformationPacked
-- scale -> put, get
def store0 (lo hi off tag : W) : W × W := (((lo &&& (((511 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (511 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((511 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (511 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load0 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (511 : W))
theorem writer0 : store0 = put 9 := rfl
theorem reader0 : load0 = SCInformationPacked.read 9 := rfl
theorem packed0 (lo hi off s x z : W) :
    let p := store0 lo hi off (SCInformationRecovery.run s 0 0 saved0)
    SCInformationRecovery.run (SCInformationPipeline.execute input0 s x) x (load0 p.1 p.2 off) output0 = s := by
  obtain ⟨fit, undo⟩ := optimal0.1 s x z
  dsimp only
  rw [writer0, reader0, recovery 9 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed0
end
