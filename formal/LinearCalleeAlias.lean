namespace LinearCalleeAlias

-- A runtime target and the optional static proof of its identity.
-- The proof is erased when a mutable slot is introduced or assigned.
structure Slot where
  target : Nat
  proof : Option Nat

abbrev Env := Nat → Slot
def Sound (forwards : Nat → Prop) (env : Env) : Prop :=
  ∀ key f, (env key).proof = some f → (env key).target = f ∧ forwards f

def bind (env : Env) (key : Nat) (v : Slot) : Env :=
  fun k => if k = key then v else env k

def aliasOf (env : Env) (dest source : Nat) := bind env dest (env source)
def write (env : Env) (dest target : Nat) := bind env dest ⟨target,none⟩

theorem alias_sound (ok : Sound p env) (d s : Nat) : Sound p (aliasOf env d s) := by
  intro k f h
  by_cases eq : k = d
  · simp [aliasOf,bind,eq] at h ⊢
    exact ok s f h
  · simp [aliasOf,bind,eq] at h ⊢
    exact ok k f h

theorem write_sound (ok : Sound p env) (d t : Nat) : Sound p (write env d t) := by
  intro k f h
  by_cases eq : k = d
  · simp [write,bind,eq] at h
  · simp [write,bind,eq] at h ⊢
    exact ok k f h

theorem mutable_source (env : Env) (d s t : Nat) :
    (aliasOf (write env s t) d s d).proof = none := by
  simp [aliasOf,write,bind]

theorem shadow (env : Env) (d s t : Nat) (ne : d ≠ s) :
    write (aliasOf env d s) s t d = env s := by
  simp [aliasOf,write,bind,ne]

inductive Step where
  | copy (dest source : Nat)
  | replace (dest target : Nat)

def applyStep (env : Env) : Step → Env
  | .copy d s => aliasOf env d s
  | .replace d t => write env d t

theorem chain (steps : List Step) (ok : Sound p env) :
    Sound p (steps.foldl applyStep env) := by
  induction steps generalizing env with
  | nil => exact ok
  | cons step tail ih =>
    cases step with
    | copy d s => exact ih (alias_sound ok d s)
    | replace d t => exact ih (write_sound ok d t)

end LinearCalleeAlias
#print axioms LinearCalleeAlias.alias_sound
#print axioms LinearCalleeAlias.write_sound
#print axioms LinearCalleeAlias.mutable_source
#print axioms LinearCalleeAlias.shadow
#print axioms LinearCalleeAlias.chain

namespace LinearCalleeAlias

-- 0 is the forwarding declaration, 1 is the duplicating declaration.
def initial : Env := fun k => ⟨k, if k = 0 then some 0 else none⟩

def exampleSteps (src mode depth : Nat) : List Step :=
  let start := match mode with
    | 0 => [Step.copy 2 src]
    | 1 => [Step.replace 2 src]
    | _ => [Step.replace 2 src, Step.replace 2 (1-src)]
  start ++ (List.range depth).map (fun i => Step.copy (3+i) (2+i))

theorem example_sound (src mode depth : Nat) :
    Sound (fun t => t = 0) ((exampleSteps src mode depth).foldl applyStep initial) := by
  apply chain
  intro k f h
  by_cases eq : k = 0 <;> simp [initial,eq] at h ⊢
  exact ⟨h,h.symm⟩

def rows : IO Unit := do
  for src in [0,1] do
    for mode in [0,1,2] do
      for depth in [0,1,2,5] do
        let result := (exampleSteps src mode depth).foldl applyStep initial
        IO.println s!"{src} {mode} {depth} {(result (2+depth)).proof.isSome}"

end LinearCalleeAlias
#print axioms LinearCalleeAlias.example_sound
