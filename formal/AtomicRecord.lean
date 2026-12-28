import Std

namespace ArrayWrite

-- The record writer supplies word cells. Packed byte buffers have the
-- same logical sequence after selecting the low byte of each cell.
def pack (xs : List UInt64) : List UInt8 := xs.map UInt64.toUInt8

def chunks (xs : List UInt8) : List (List UInt8) :=
  if _h : xs = [] then [] else xs.take 256 :: chunks (xs.drop 256)
termination_by xs.length
decreasing_by
  have : 0 < xs.length := List.length_pos_iff.mpr _h
  simp
  omega

theorem exact (xs : List UInt8) : (chunks xs).flatten = xs := by
  induction xs using chunks.induct with
  | case1 => simp [chunks]
  | case2 xs h ih =>
    rw [chunks, dif_neg h, List.flatten_cons, ih, List.take_append_drop]

theorem bounded (xs : List UInt8) (part : List UInt8) (mem : part ∈ chunks xs) :
    0 < part.length ∧ part.length ≤ 256 := by
  induction xs using chunks.induct with
  | case1 => simp [chunks] at mem
  | case2 xs h ih =>
    rw [chunks, dif_neg h, List.mem_cons] at mem
    rcases mem with rfl | rest
    · have : 0 < xs.length := List.length_pos_iff.mpr h
      rw [List.length_take]
      omega
    · exact ih rest

#print axioms exact
#print axioms bounded
end ArrayWrite

namespace AtomicRecord

abbrev Bytes := List UInt8
abbrev FileState := Option Bytes

-- A writer owns a private inode. 'count' is the length of the accepted
-- prefix, with failed writes stopping immediately. No external unlink.
structure Attempt where
  bytes : Bytes
  count : Nat
  synced : Bool
  canLink : Bool
  dirSynced : Bool
  fileClosed : Bool
  dirClosed : Bool

def confirmed (a : Attempt) := a.dirSynced && a.fileClosed && a.dirClosed

def staged (a : Attempt) := (ArrayWrite.chunks a.bytes).flatten.take a.count

def publish (old : FileState) (a : Attempt) : FileState × Bool :=
  if old = none ∧ a.count = a.bytes.length ∧ a.synced ∧ a.canLink then
    (some (staged a), confirmed a)
  else (old, false)

theorem incomplete (old : FileState) (a : Attempt) (h : a.count ≠ a.bytes.length) :
    publish old a = (old, false) := by simp [publish, h]

theorem unsynced (old : FileState) (a : Attempt) (h : a.synced = false) :
    publish old a = (old, false) := by simp [publish, h]

theorem unavailable (old : FileState) (a : Attempt) (h : a.canLink = false) :
    publish old a = (old, false) := by simp [publish, h]

theorem linked (a : Attempt) (h : a.count = a.bytes.length)
    (s : a.synced) (l : a.canLink) :
    publish none a = (some a.bytes, confirmed a) := by
  simp [publish, staged, ArrayWrite.exact, h, s, l]

theorem success (old : FileState) (a : Attempt) (h : (publish old a).2) :
    old = none ∧ (publish old a).1 = some a.bytes ∧ a.dirSynced ∧ a.fileClosed ∧ a.dirClosed := by
  unfold publish at *
  split at h <;> rename_i cond
  · simp [cond.1, staged, ArrayWrite.exact, cond.2.1, cond.2.2.1, cond.2.2.2] at *
    simpa [confirmed, and_assoc] using h
  · contradiction

-- Once the name is visible, a failed directory sync or close cannot
-- roll it back. Repeating the call cannot replace the visible bytes.
theorem unconfirmed (a : Attempt) (h : a.count = a.bytes.length)
    (s : a.synced) (l : a.canLink)
    (e : a.dirSynced = false ∨ a.fileClosed = false ∨ a.dirClosed = false) :
    publish none a = (some a.bytes, false) := by
  rw [linked a h s l]
  rcases e with f | f | f <;> simp [confirmed, f]

-- Assume the directory sync commits its entry and no later external
-- mutations. A crash before it can retain or lose the new name.
def recover (a : Attempt) (survives : Bool) : FileState :=
  if a.dirSynced || survives then (publish none a).1 else none

theorem confirmed_recovery (a : Attempt) (ok : (publish none a).2) (survives : Bool) :
    recover a survives = some a.bytes := by
  obtain ⟨_, bytes, sync, _, _⟩ := success none a ok
  simp [recover, sync, bytes]

-- Serialize at linkat, including writers whose close later fails.
def run : FileState → List Attempt → FileState × Nat
  | old, [] => (old, 0)
  | old, a :: rest =>
    let (next, ok) := publish old a
    let (last, wins) := run next rest
    (last, wins + ok.toNat)

theorem preserved (b : Bytes) (xs : List Attempt) :
    run (some b) xs = (some b, 0) := by
  induction xs with
  | nil => rfl
  | cons a rest ih => simp [run, publish, ih]

theorem exclusive (xs : List Attempt) :
    (run none xs).2 ≤ 1 ∧
    ((run none xs).1 = none ∨ ∃ a ∈ xs, (run none xs).1 = some a.bytes ∧
      a.count = a.bytes.length ∧ a.synced ∧ a.canLink) := by
  induction xs with
  | nil => simp [run]
  | cons a rest ih =>
    by_cases c : a.count = a.bytes.length ∧ a.synced ∧ a.canLink
    · rw [run, linked a c.1 c.2.1 c.2.2]
      simp only [preserved]
      exact ⟨by cases (confirmed a) <;> decide, Or.inr ⟨a, by simp, rfl, c⟩⟩
    · have skip : publish none a = (none, false) := by simp [publish, c]
      rw [run, skip]
      refine ⟨ih.1, ih.2.imp_right ?_⟩
      rintro ⟨b, hb, h⟩
      exact ⟨b, List.mem_cons_of_mem _ hb, h⟩

#print axioms incomplete
#print axioms unsynced
#print axioms unavailable
#print axioms linked
#print axioms success
#print axioms unconfirmed
#print axioms confirmed_recovery
#print axioms preserved
#print axioms exclusive
end AtomicRecord
