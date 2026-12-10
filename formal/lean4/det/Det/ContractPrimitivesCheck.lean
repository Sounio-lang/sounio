/- RED checks for the S2 contract-primitives surface. -/
import Det.Binary32

namespace Det.Binary32

def contractRest : RefSem := fun _ _ => 0

example : Prim.arity .bitcastF32ToI32 = 1 := by decide
example : Prim.arity .bitcastI32ToF32 = 1 := by decide
example : Prim.arity .iadd = 2 := by decide
example : Prim.arity .isub = 2 := by decide
example : Prim.arity .ashr = 2 := by decide
example : Prim.arity .shl = 2 := by decide
example : Prim.arity .cmpLe = 2 := by decide
example : Prim.arity .cmpGe = 2 := by decide
example : Prim.arity .cmpUnordered = 2 := by decide
example : Prim.arity .select = 3 := by decide
example : Prim.retBase .cmpLe = .pred := by rfl
example : Prim.retBase .select = .f32 := by rfl

example : refSemWith .afterRounding contractRest .bitcastF32ToI32 [0x7fc00001] = 0x7fc00001 := by rfl
example : refSemWith .afterRounding contractRest .bitcastI32ToF32 [0x7fc00001] = 0x7fc00001 := by rfl
example : refSemWith .afterRounding contractRest .iadd [0xffffffff, 1] = 0 := by decide
example : refSemWith .afterRounding contractRest .isub [0, 1] = 0xffffffff := by decide
example : refSemWith .afterRounding contractRest .ashr [0xffffffff, 1] = 0xffffffff := by decide
example : refSemWith .afterRounding contractRest .shl [1, 23] = 0x00800000 := by decide
example : refSemWith .afterRounding contractRest .cmpLe [1, 0] = 1 := by decide
example : refSemWith .afterRounding contractRest .cmpGe [0, 1] = 1 := by decide
example : refSemWith .afterRounding contractRest .cmpUnordered [0x7fc00001, 0] = 1 := by decide
theorem bitcast_preserves_payload :
    refSemWith .afterRounding contractRest .bitcastF32ToI32 [0x7fc00001] = 0x7fc00001 := by rfl

theorem i32_add_wrap :
    refSemWith .afterRounding contractRest .iadd [0xffffffff, 1] = 0 := by decide

theorem i32_sub_wrap :
    refSemWith .afterRounding contractRest .isub [0, 1] = 0xffffffff := by decide

theorem i32_ashr_sign_extends :
    refSemWith .afterRounding contractRest .ashr [0xffffffff, 1] = 0xffffffff := by decide

theorem i32_shl_wrap :
    refSemWith .afterRounding contractRest .shl [1, 23] = 0x00800000 := by decide

theorem cmp_unordered_nan :
    refSemWith .afterRounding contractRest .cmpUnordered [0x7fc00001, 0] = 1 := by decide

theorem select_predicate :
    refSemWith .afterRounding contractRest .select [1, 0x3f800000, 0x40000000] = 0x3f800000 := by decide

#print axioms bitcast_preserves_payload
#print axioms i32_add_wrap
#print axioms i32_sub_wrap
#print axioms i32_ashr_sign_extends
#print axioms i32_shl_wrap
#print axioms cmp_unordered_nan
#print axioms select_predicate
#print axioms det_agree_binary32

end Det.Binary32
