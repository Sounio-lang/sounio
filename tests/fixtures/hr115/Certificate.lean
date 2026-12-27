import SCInformationInverse
import SCInformationAffine
import SCInformationRecovery
-- root source SHA-256 2ed2f439b3a3b2f1268c9efdefab2c8038f71039270a8de933a86db8d26d2a17

section
open Sounio.SCInformationRecovery
-- double -> save_double, undo_double (1 bit)
def input0 : Sounio.SCInformationAffine.Term := (.add .state .state)
def saved0 : Tree := (.shr .arg 63)
def output0 : Tree := (.add (.shr (.mul (.lit 1) (.sub .arg (.lit 0))) 1) (.mul .tag (.lit 9223372036854775808)))
theorem optimal0 : Optimal input0 saved0 output0 1 false :=
  certified input0 saved0 output0 1 false 1 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal0
end

section
open Sounio.SCInformationRecovery
-- mix -> save_mix, undo_mix (2 bits)
def input1 : Sounio.SCInformationAffine.Term := (.add (.left 12 .state) (.sub .side (.lit 7)))
def saved1 : Tree := (.shr .arg 62)
def output1 : Tree := (.add (.shr (.mul (.lit 12297829382473034411) (.sub .arg (.add (.mul (.lit 1) .side) (.lit 18446744073709551609)))) 2) (.mul .tag (.lit 4611686018427387904)))
theorem optimal1 : Optimal input1 saved1 output1 2 true :=
  certified input1 saved1 output1 2 true 12297829382473034411 (by decide) rfl rfl (Or.inl rfl) rfl rfl
#print axioms optimal1
end

section
open Sounio.SCInformationRecovery
-- odd -> save_odd, undo_odd (0 bits)
def input2 : Sounio.SCInformationAffine.Term := (.left 3 .state)
def saved2 : Tree := (.lit 0)
def output2 : Tree := (.mul (.lit 12297829382473034411) (.sub .arg (.lit 0)))
theorem optimal2 : Optimal input2 saved2 output2 0 false :=
  certified input2 saved2 output2 0 false 12297829382473034411 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal2
end

section
open Sounio.SCInformationRecovery
-- zero -> save_zero, undo_zero (64 bits)
def input3 : Sounio.SCInformationAffine.Term := (.sub .state .state)
def saved3 : Tree := .arg
def output3 : Tree := .tag
theorem optimal3 : Optimal input3 saved3 output3 64 false :=
  certified input3 saved3 output3 64 false 0 (by decide) rfl rfl (Or.inr rfl) rfl rfl
#print axioms optimal3
end
