import ClockCheckpoint

namespace ClockReference
open ClockCheckpoint

structure Session where
  live : Image
  required : Bool
  deriving DecidableEq

structure Reference where
  image : Image
  distinctFile : Bool

def allowed (s : Session) (disk : Image) (r : Option Reference) : Bool :=
  match r with
  | none => !s.required
  | some ref => ref.distinctFile && decide (ref.image = disk)

def resume (s : Session) (disk : Image) (id n : Nat) (r : Option Reference) : Session :=
  if allowed s disk r && accepts s.live disk id n
  then ⟨disk, r.isSome⟩ else s

theorem noDowngrade (s : Session) (disk : Image) (id n : Nat) (pinned : s.required = true) :
    resume s disk id n none = s := by simp [resume, allowed, pinned]

theorem staysRequired (s : Session) (disk : Image) (id n : Nat) (r : Option Reference)
    (pinned : s.required = true) : (resume s disk id n r).required = true := by
  cases r with
  | none => rw [noDowngrade s disk id n pinned, pinned]
  | some ref => unfold resume; split <;> simp [pinned]

theorem aliasRefused (s : Session) (disk image : Image) (id n : Nat) :
    resume s disk id n (some ⟨image,false⟩) = s := by simp [resume,allowed]

theorem anyMismatch (s : Session) (disk image : Image) (id n pos : Nat)
    (diff : disk.ticks[pos]? ≠ image.ticks[pos]?) :
    resume s disk id n (some ⟨image,true⟩) = s := by
  have neq : image ≠ disk := by intro h; subst image; exact diff rfl
  simp [resume,allowed,neq]

theorem agreement (s : Session) (disk : Image) (id n : Nat)
    (valid : accepts s.live disk id n = true) :
    resume s disk id n (some ⟨disk,true⟩) = ⟨disk,true⟩ := by
  simp [resume,allowed,valid]

theorem sameInvalid (s : Session) (disk : Image) (id n : Nat)
    (invalid : accepts s.live disk id n = false) :
    resume s disk id n (some ⟨disk,true⟩) = s := by
  simp [resume,invalid]

theorem scratchSize (n : Nat) (h : n ≤ 1152921504606846939) :
    (n+4)*8 + 256 ≤ 9223372036854775807 := by omega

#print axioms noDowngrade
#print axioms staysRequired
#print axioms aliasRefused
#print axioms anyMismatch
#print axioms agreement
#print axioms sameInvalid
#print axioms scratchSize

end ClockReference
