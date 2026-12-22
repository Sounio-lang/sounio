import SCInformationInverse
import SCInformationAffine
import SCInformationRecovery
import SCInformationPipeline
set_option maxRecDepth 8192
-- root source SHA-256 4af61073187151cdabbfe89d0ddc39cd7d26f881b84753c2d2f7095b12552532

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages start -> stage_one
-- offset -> keep_two, undo_offset (2 bits)
def input0 : List Sounio.SCInformationAffine.Term := [(.add (.left 3 .state) .side), (.left 4 .state)]
def saved0 : Tree := (.shr .arg 62)
def output0 : Tree := (.add (.shr (.mul (.lit 12297829382473034411) (.sub .arg (.add (.mul (.lit 4) .side) (.lit 0)))) 2) (.mul .tag (.lit 4611686018427387904)))
theorem optimal0 : GlobalOptimal input0 saved0 output0 2 true :=
  certified_pipeline input0 saved0 output0 2 true 12297829382473034411 (by decide) rfl rfl (Or.inl rfl) rfl rfl
#print axioms optimal0
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages start -> finish
-- cancel -> keep_none, undo_cancel (0 bits)
def input1 : List Sounio.SCInformationAffine.Term := [(.add (.left 3 .state) .side), (.sub .state .side)]
def saved1 : Tree := (.lit 0)
def output1 : Tree := (.mul (.lit 12297829382473034411) (.sub .arg (.lit 0)))
theorem optimal1 : GlobalOptimal input1 saved1 output1 0 false :=
  certified_pipeline input1 saved1 output1 0 false 12297829382473034411 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal1
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages scale40 -> scale40
-- saturated -> keep_all, undo_all (64 bits)
def input2 : List Sounio.SCInformationAffine.Term := [(.left 1099511627776 .state), (.left 1099511627776 .state)]
def saved2 : Tree := .arg
def output2 : Tree := .tag
theorem optimal2 : GlobalOptimal input2 saved2 output2 64 false :=
  certified_pipeline input2 saved2 output2 64 false 0 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal2
end

section
open Sounio.SCInformationRecovery
open Sounio.SCInformationPipeline
-- stages stage_one -> stage_two -> stage_three
-- pipeline -> checkpoint, restore (5 bits)
def input3 : List Sounio.SCInformationAffine.Term := [(.left 4 .state), (.right .state 8), (.left 3 .state)]
def saved3 : Tree := (.shr .arg 59)
def output3 : Tree := (.add (.shr (.mul (.lit 12297829382473034411) (.sub .arg (.lit 0))) 5) (.mul .tag (.lit 576460752303423488)))
theorem optimal3 : GlobalOptimal input3 saved3 output3 5 false :=
  certified_pipeline input3 saved3 output3 5 false 12297829382473034411 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal3
end
