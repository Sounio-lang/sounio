import SCInformationInverse
import SCInformationPacked
import SCInformationAffine
import SCInformationRecovery
import SCInformationPipeline
set_option maxRecDepth 8192
-- root source SHA-256 70c5c250755fcbdc602c691b8d0461e92fcafd0fe05bf2bf88ba94165b794726

section
open Sounio.SCInformationRecovery
-- double_state -> high, undo_double (1 bit)
def input0 : Sounio.SCInformationAffine.Term := (.right .state 2)
def saved0 : Tree := (.shr .arg 63)
def output0 : Tree := (.add (.shr (.mul (.lit 1) (.sub .arg (.lit 0))) 1) (.mul .tag (.lit 9223372036854775808)))
theorem optimal0 : Optimal input0 saved0 output0 1 false :=
  certified input0 saved0 output0 1 false 1 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal0
end

section
open Sounio Sounio.SCInformationPacked
-- double_state -> write_one, read_one
def store0 (lo hi off tag : W) : W × W := (((lo &&& (((1 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (1 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((1 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (1 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load0 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (1 : W))
theorem writer0 : store0 = put 1 := rfl
theorem reader0 : load0 = SCInformationPacked.read 1 := rfl
theorem packed0 (lo hi off s x z : W) :
    let p := store0 lo hi off (SCInformationRecovery.run s 0 0 saved0)
    SCInformationRecovery.run (SCInformationAffine.eval s x input0) z (load0 p.1 p.2 off) output0 = s := by
  obtain ⟨fit, undo⟩ := optimal0.1 s x z
  dsimp only
  rw [writer0, reader0, recovery 1 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed0
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages start -> stage_one
-- offset -> keep_two, undo_offset (2 bits)
def input1 : List Sounio.SCInformationAffine.Term := [(.add (.left 3 .state) .side), (.left 4 .state)]
def saved1 : Tree := (.shr .arg 62)
def output1 : Tree := (.add (.shr (.mul (.lit 12297829382473034411) (.sub .arg (.add (.mul (.lit 4) .side) (.lit 0)))) 2) (.mul .tag (.lit 4611686018427387904)))
theorem optimal1 : GlobalOptimal input1 saved1 output1 2 true :=
  certified_pipeline input1 saved1 output1 2 true 12297829382473034411 (by decide) rfl rfl (Or.inl rfl) rfl rfl
#print axioms optimal1
end

section
open Sounio Sounio.SCInformationPacked
-- offset -> write_two, read_two
def store1 (lo hi off tag : W) : W × W := (((lo &&& (((3 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (3 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((3 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (3 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load1 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (3 : W))
theorem writer1 : store1 = put 2 := rfl
theorem reader1 : load1 = SCInformationPacked.read 2 := rfl
theorem packed1 (lo hi off s x z : W) :
    let p := store1 lo hi off (SCInformationRecovery.run s 0 0 saved1)
    SCInformationRecovery.run (SCInformationPipeline.execute input1 s x) x (load1 p.1 p.2 off) output1 = s := by
  obtain ⟨fit, undo⟩ := optimal1.1 s x z
  dsimp only
  rw [writer1, reader1, recovery 2 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed1
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages start -> finish
-- cancel -> keep_none, undo_cancel (0 bits)
def input2 : List Sounio.SCInformationAffine.Term := [(.add (.left 3 .state) .side), (.sub .state .side)]
def saved2 : Tree := (.lit 0)
def output2 : Tree := (.mul (.lit 12297829382473034411) (.sub .arg (.lit 0)))
theorem optimal2 : GlobalOptimal input2 saved2 output2 0 false :=
  certified_pipeline input2 saved2 output2 0 false 12297829382473034411 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal2
end

section
open Sounio Sounio.SCInformationPacked
-- cancel -> put_none, get_none
def store2 (lo hi off tag : W) : W × W := (((lo &&& (((0 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (0 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((0 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (0 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load2 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (0 : W))
theorem writer2 : store2 = put 0 := rfl
theorem reader2 : load2 = SCInformationPacked.read 0 := rfl
theorem packed2 (lo hi off s x z : W) :
    let p := store2 lo hi off (SCInformationRecovery.run s 0 0 saved2)
    SCInformationRecovery.run (SCInformationPipeline.execute input2 s x) z (load2 p.1 p.2 off) output2 = s := by
  obtain ⟨fit, undo⟩ := optimal2.1 s x z
  dsimp only
  rw [writer2, reader2, recovery 0 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed2
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages scale40 -> scale40
-- saturated -> keep_all, undo_all (64 bits)
def input3 : List Sounio.SCInformationAffine.Term := [(.left 1099511627776 .state), (.left 1099511627776 .state)]
def saved3 : Tree := .arg
def output3 : Tree := .tag
theorem optimal3 : GlobalOptimal input3 saved3 output3 64 false :=
  certified_pipeline input3 saved3 output3 64 false 0 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal3
end

section
open Sounio Sounio.SCInformationPacked
-- saturated -> put_all, get_all
def store3 (lo hi off tag : W) : W × W := (((lo &&& (((18446744073709551615 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (18446744073709551615 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((18446744073709551615 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (18446744073709551615 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load3 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (18446744073709551615 : W))
theorem writer3 : store3 = put 64 := rfl
theorem reader3 : load3 = SCInformationPacked.read 64 := rfl
theorem packed3 (lo hi off s x z : W) :
    let p := store3 lo hi off (SCInformationRecovery.run s 0 0 saved3)
    SCInformationRecovery.run (SCInformationPipeline.execute input3 s x) z (load3 p.1 p.2 off) output3 = s := by
  obtain ⟨fit, undo⟩ := optimal3.1 s x z
  dsimp only
  rw [writer3, reader3, recovery 64 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed3
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages stage_one -> stage_two -> stage_three
-- pipeline -> checkpoint, restore (5 bits)
def input4 : List Sounio.SCInformationAffine.Term := [(.left 4 .state), (.right .state 8), (.left 3 .state)]
def saved4 : Tree := (.shr .arg 59)
def output4 : Tree := (.add (.shr (.mul (.lit 12297829382473034411) (.sub .arg (.lit 0))) 5) (.mul .tag (.lit 576460752303423488)))
theorem optimal4 : GlobalOptimal input4 saved4 output4 5 false :=
  certified_pipeline input4 saved4 output4 5 false 12297829382473034411 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal4
end

section
open Sounio Sounio.SCInformationPacked
-- pipeline -> put, get
def store4 (lo hi off tag : W) : W × W := (((lo &&& (((31 : W) <<< (off &&& (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| ((tag &&& (31 : W)) <<< (off &&& (63 : W)).toNat)), ((hi &&& ((((31 : W) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat) ^^^ (18446744073709551615 : W))) ||| (((tag &&& (31 : W)) >>> (1 : W).toNat) >>> ((off &&& (63 : W)) ^^^ (63 : W)).toNat)))
def load4 (lo hi off : W) : W := (((lo >>> (off &&& (63 : W)).toNat) ||| ((hi <<< (1 : W).toNat) <<< ((off &&& (63 : W)) ^^^ (63 : W)).toNat)) &&& (31 : W))
theorem writer4 : store4 = put 5 := rfl
theorem reader4 : load4 = SCInformationPacked.read 5 := rfl
theorem packed4 (lo hi off s x z : W) :
    let p := store4 lo hi off (SCInformationRecovery.run s 0 0 saved4)
    SCInformationRecovery.run (SCInformationPipeline.execute input4 s x) z (load4 p.1 p.2 off) output4 = s := by
  obtain ⟨fit, undo⟩ := optimal4.1 s x z
  dsimp only
  rw [writer4, reader4, recovery 5 (by decide) _ _ _ _ fit]
  exact undo
#print axioms packed4
end
