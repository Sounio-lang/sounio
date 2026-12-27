import SCInformationInverse
open Sounio.SCInformationContract
-- root source SHA-256 cc88bed2b2a6265df5d5992cd2500a46143e604232ebc97fd613dc22c292d4a1

-- flip -> unflip
def input0 : Term := (.xor .state (.lit 42))
def output0 : Term := (.xor .state (.lit 42))
theorem roundtrip0 : Inverse input0 output0 false :=
  certified_alone input0 output0 rfl rfl rfl rfl
#print axioms roundtrip0

-- cancel -> restore
def input1 : Term := (.xor (.xor .state .side) .side)
def output1 : Term := (.xor .state (.lit 0))
theorem roundtrip1 : Inverse input1 output1 false :=
  certified_alone input1 output1 rfl rfl rfl rfl
#print axioms roundtrip1

-- mask -> unmask
def input2 : Term := (.xor .state .side)
def output2 : Term := (.xor .state (.xor (.lit 0) (.band .side (.lit 18446744073709551615))))
theorem roundtrip2 : Inverse input2 output2 true :=
  certified_given input2 output2 rfl rfl rfl
#print axioms roundtrip2

-- mix -> undo_mix
def input3 : Term := (.xor (.xor .state (.band .side (.lit 85))) (.lit 42))
def output3 : Term := (.xor .state (.xor (.lit 42) (.band .side (.lit 85))))
theorem roundtrip3 : Inverse input3 output3 true :=
  certified_given input3 output3 rfl rfl rfl
#print axioms roundtrip3
