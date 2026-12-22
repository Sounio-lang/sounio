import SCInformationInverse
import SCInformationAffine
-- root source SHA-256 ea4d45bca559286b829b73b786435bf4346d6cc61313186a700e91517b1fbca8

section
open Sounio.SCInformationAffine

-- encode -> decode
def input0 : Term := (.add (.left 3 .state) (.add (.right .side 5) (.lit 7)))
def output0 : Term := (.left 12297829382473034411 (.sub .state (.add (.left 5 .side) (.lit 7))))
theorem roundtrip0 : Inverse input0 output0 true :=
  certified input0 output0 true 12297829382473034411 rfl (Or.inl rfl) rfl
#print axioms roundtrip0
end

section
open Sounio.SCInformationAffine

-- shift -> unshift
def input1 : Term := (.add .state (.lit 1))
def output1 : Term := (.left 1 (.sub .state (.lit 1)))
theorem roundtrip1 : Inverse input1 output1 false :=
  certified input1 output1 false 1 rfl (Or.inr rfl) rfl
#print axioms roundtrip1
end

section
open Sounio.SCInformationAffine

-- flip -> undo
def input2 : Term := (.sub (.add .side (.lit 9)) (.add .side (.right .state 7)))
def output2 : Term := (.left 10540996613548315209 (.sub .state (.lit 9)))
theorem roundtrip2 : Inverse input2 output2 false :=
  certified input2 output2 false 10540996613548315209 rfl (Or.inr rfl) rfl
#print axioms roundtrip2
end
