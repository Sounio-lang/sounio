import Sporos.Lineage

namespace Sporos

example (o : Origin) (v : ValL) : (tagL o v).w = v.w := by
  rfl

example (pr : Prog) (ph : Phys) (n : Nat) (s : StL) :
    runL pr ph n s = runL pr ph n s := by
  rfl

end Sporos
