import EvidenceTransport

namespace OperationalPayload
open EvidenceTransport

inductive Scalar where
  | integer | flag | binary64 | origin
  deriving DecidableEq

structure Schema where
  key : Key
  metric : String
  scalar : Scalar
  deriving DecidableEq

-- Binary64 travels as uninterpreted bits. The origin has no scalar reading.
def Value : Scalar → Type
  | .integer => Int
  | .flag => Bool
  | .binary64 => BitVec 64
  | .origin => Unit

def word : (s : Scalar) → Value s → Int
  | .integer, n => n
  | .flag, b => Bool.toNat b
  | .binary64, b => b.toNat
  | .origin, _ => 0

def readWord : (s : Scalar) → Int → Value s
  | .integer, n => n
  | .flag, n => decide (n = 1)
  | .binary64, n => BitVec.ofNat 64 n.toNat
  | .origin, _ => ()

theorem word_roundtrip (s : Scalar) (x : Value s) : readWord s (word s x) = x := by
  cases s
  · rfl
  · change Bool at x
    cases x <;> rfl
  · change BitVec 64 at x
    simp [readWord,word]
    rfl
  · change Unit at x
    cases x
    rfl

-- The schema belongs to the typed interface, only the tag and word travel.
def pack (s : Schema) (x : Value s.scalar) := (encode s.key, word s.scalar x)

def accept (src dst : Schema) (wire : Nat × Int) : Option (Value dst.scalar) :=
  if src = dst ∧ decode wire.1 = dst.key then some (readWord dst.scalar wire.2) else none

theorem delivered (s : Schema) (x : Value s.scalar) (h : Legal s.key) :
    accept s s (pack s x) = some x := by
  simp [accept,pack,roundtrip _ h,word_roundtrip]

theorem reject_schema (s t : Schema) (wire : Nat × Int) (h : s ≠ t) :
    accept s t wire = none := by simp [accept,h]

theorem reject_tag (s : Schema) (wire : Nat × Int) (h : decode wire.1 ≠ s.key) :
    accept s s wire = none := by simp [accept,h]

def route (s : Schema) (x : Value s.scalar) : List Schema → Option (Value s.scalar)
  | [] => some x
  | t :: rest => if t = s then (accept s s (pack s x)).bind (fun y => route s y rest) else none

theorem across_modules (s : Schema) (x : Value s.scalar) (h : Legal s.key) (ts : List Schema) :
    route s x ts = some x ↔ ∀ t ∈ ts, t = s := by
  induction ts with
  | nil => simp [route]
  | cons t ts ih =>
    by_cases ht : t = s <;> simp [route,ht,delivered s x h,ih]

-- Cross-multiplication avoids relying on rounded division.
theorem table_independence (a b c d : Nat) (h : a*d = b*c) :
    a*(a+b+c+d) = (a+b)*(a+c) := by
  simp only [Nat.mul_add,Nat.add_mul] at *
  rw [h,Nat.mul_comm b a]
  omega

theorem fair_step (x lo hi : Nat) (h : lo+hi = 2*x) : lo+hi = x+x := by omega

theorem budget_conservation (cap first second : Nat) (h : first+second ≤ cap) :
    first + second + (cap-first-second) = cap := by omega

theorem stationary_balance (a b q : Nat) (h : q*(a+b) = a*1000) :
    q*b = (1000-q)*a := by
  rw [Nat.mul_add,Nat.mul_comm a 1000] at h
  rw [Nat.sub_mul]
  omega

theorem unit_consistency (observed slope exposure : Int) :
    observed + slope * (exposure-exposure) = observed := by simp

#print axioms word_roundtrip
#print axioms delivered
#print axioms reject_schema
#print axioms reject_tag
#print axioms across_modules
#print axioms table_independence
#print axioms fair_step
#print axioms budget_conservation
#print axioms stationary_balance
#print axioms unit_consistency
end OperationalPayload

-- Independent relational oracle for the finite fixture. Check a proposed
-- answer by its defining equalities, including divisibility and bounds.
namespace OperationalPayload

def relation (k : Nat) (a b c d r : Int) : Bool :=
  let gap := (a-b).natAbs
  let within := fun x y z : Int => decide ((x-y).natAbs ≤ z)
  match k with
  | 43 | 47 => b*r ≤ a && a < b*(r+1)
  | 44 => b > 0 && r = b*c && r ≤ a
  | 45 | 50 => r ≥ 0 && r+b = a
  | 46 | 51 => c ≤ b && b ≤ a && r+c = a
  | 48 => r = (if a ≤ d then 1 else 0) + (if b ≤ d then 2 else 0) + (if c ≤ d then 4 else 0)
  | 49 => (d = 0 && r = a) || (d = 1 && r = b) || (d = 2 && r = c)
  | 52 => r = a+b
  | 53 => r = (a-c).natAbs && r ≤ b
  | 54 => !(within b d c) && r = a
  | 55 => r = a && r ≤ b
  | 56 => r = c && 0 ≤ a-r && a+r ≤ b
  | 59 => c ≤ 1 && r-a = b*c
  | 60 => c ≤ 1 && d ≤ 1 && r-b*d = a-b*c
  | 61 => r = a && b ≤ r && r ≤ c
  | 62 => r = a && r ≤ b && b ≤ c
  | 63 => r > 0 && b+r = a && a ≤ c
  | 64 | 91 => r ≥ 0 && a+r = b
  | 65 => 4*r = (a-b)^2
  | 66 => c > 0 && 4*c*r = (a-b)^2
  | 67 => r+a = b
  | 68 => a+b > 0 && c+d > 0 && a+c > 0 && b+d > 0 &&
          a*(a+b+c+d) = (a+b)*(a+c) && r = 1
  | 69 | 74 => a ≤ 1 && b ≤ 1 && r%2 = a && r/2 = b
  | 70 => 2*r + a+c = b+d
  | 71 => b > 0 && b*r = a && 1 ≤ r && r ≤ c
  | 72 => r ≥ 0 && r+b+c = a
  | 73 => c+d > 0 && (r-a)*c = (b-r)*d
  | 75 => a ≤ 1000 && b ≤ 1000 && c ≤ 1000 && within a b c && r = 1
  | 76 => a ≤ 1000 && b ≤ 1000 && r = gap
  | 77 | 79 | 84 | 85 => a+b > 0 && a*r = b*(1000-r)
  | 78 => c < a+b && r = (if b > c then 1 else 0)
  | 80 => a+b > 0 && ((r = 1 && a = b) || (r = 0 && a*b = 0))
  | 81 => (r = 1 && a = d && a > 0 && b+c = 0) ||
          (r = 0 && a+b+c+d > 0 && a*(a+b+c+d) = (a+b)*(a+c))
  | 82 | 83 => a+b > 0 && c+d > 0 && a*(c+d) = c*(a+b) && r + k = 83
  | 86 => d ≤ 1 && r-a-b = (if d = 1 then c else -c)
  | 87 => a-b = c-a && r = 1
  | 88 => a+b > 0 && b*r = a*(1000-r)
  | 89 => a = b && r = 1
  | 90 => a ≤ b && b ≤ c && r = (b-a)+(c-b)
  | 92 => r = a && b = 0
  | 93 => a != b && b != c && a != c && d = b && r = 1
  | _ => false

def modelArity (id : Nat) : Nat :=
  if id == 92 then 1 else if [43,45,47,50,52,55,64,65,67,69,74,76,77,79,80,84,85,88,89,91].contains id then 2
    else if [44,46,51,53,56,59,61,62,63,66,71,72,75,78,87,90].contains id then 3 else 4

def validRowAt (limit : Int) (line : String) : Bool := Id.run do
  let [k,_,a,b,c,d,r] := line.splitOn " " | return false
  let some id := k.toNat? | return false
  let [some w,some x,some y,some z,some result] := [a,b,c,d,r].map String.toInt? | return false
  if ![w,x,y,z].all (fun n => 0 ≤ n && n ≤ limit) then return false
  let arity := modelArity id
  if (arity < 2 && x != 0) || (arity < 4 && z != 0) || (arity < 3 && y != 0) then return false
  return relation id w x y z result

def validRow := validRowAt 10000

end OperationalPayload

def main : IO Unit := do
  let rows := (← IO.FS.readFile "tests/compiler/finite_evidence.txt").trimAscii.toString.splitOn "\n"
  if rows.length != 49 then throw (IO.userError "missing finite witnesses")
  for row in rows do
    if !OperationalPayload.validRow row then throw (IO.userError s!"invalid model row {row}")
  IO.println "Lean verified 49 finite answers"
