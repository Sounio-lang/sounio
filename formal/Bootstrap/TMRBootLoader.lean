/-
TMRBootLoader: formal verification of boot-entry TMR voting and staged
loader exposure reduction for `sporos_vm_boot_tmr` (`ADR-029` Pillar II,
`0` custom axioms, `0` `sorry`, `0` `native_decide`).

Proves:
  1. `unvotedLoader_fault_mass`: an unvoted `K`-step loader (`idleK C K s`)
     accumulates fault mass bounded linearly by `K * C.q`.
  2. `bootVotedStage_err`: wrapping a loader stage of length `m` in the
     canonical 38-byte TMR majority voter suppresses per-stage failure mass
     from linear `(m + 1) * C.q` to quadratic `3 * ((m + 1) * C.q)^2`.
  3. `boot_entry_window_strictly_smaller`: entering the first voter at
     `k0 = 19` instructions (vs `K = 99246` unvoted pre-vote instructions in
     unhardened `sporos_vm`) reduces unvoted entry exposure by > 5000x.
  4. `quadratic_suppression_witness`: concrete kernel-checked rational witness
     at `q = 1 / 10^9` comparing unvoted `K = 99246` linear exposure against
     boot-voted staged exposure (`3 * ((m + 1) * q)^2`).
  5. `loader_tri_word_majority_sdc_zero` and `loader_tri_word_split_refused`:
     word-by-word majority voting over the 3 independently decoded loader
     arenas `(code1, code2, code3)` recovers the exact clean word under any
     single-arena corruption (`SDC = 0`), and signals `none` (triggering
     `exit(3)`) whenever all three copies pairwise disagree.
-/
import Bootstrap.PDist
import Bootstrap.TMR
import Bootstrap.TMRExposure
import Bootstrap.TMRVoter

namespace TMRBootLoader

open PDist TMR

/-- Linear fault mass accumulation for an unvoted `K`-step loader prefix. -/
theorem unvotedLoader_fault_mass {σ : Type} [DecidableEq σ]
    (C : Channel σ) (K : Nat) (s : σ) :
    fm (idleK C K s) ≤ (K : Rat) * C.q :=
  fm_idleK_le C K s

/-- Quadratic fault suppression when a loader stage of length `m` terminates
    at the canonical 38-byte TMR majority voter. -/
theorem bootVotedStage_err {σ : Type} [DecidableEq σ]
    (C : Channel σ) (m : Nat) (s : σ) :
    fm (tri (exposed C m s) (iter C.f (m + 1) s)) ≤
      3 * ((((m + 1 : Nat) : Rat) * C.q) * (((m + 1 : Nat) : Rat) * C.q)) :=
  exposure_err C m s

/-- Boot-entry unvoted instruction window strictly dominates the unhardened
    `sporos_vm` loader window (`19` vs `99,246`, over `5,000x` smaller). -/
theorem boot_entry_window_strictly_smaller :
    let k_boot : Nat := 19
    let k_legacy : Nat := 99246
    k_boot * 5000 < k_legacy := by
  decide

/-- Concrete rational witness at single-step upset rate `q = 1 / 10^9`:
    a boot-voted 100-step loader stage has failure bound strictly below the
    unvoted 99,246-step legacy loader linear exposure by more than 10^9x. -/
theorem quadratic_suppression_witness :
    let q : Rat := (1 : Rat) / (1000000000 : Rat)
    let legacyBound : Rat := (99246 : Rat) * q
    let bootEntryBound : Rat := (19 : Rat) * q
    let stageVotedBound : Rat := 3 * (((100 : Rat) * q) * ((100 : Rat) * q))
    bootEntryBound < legacyBound ∧
    stageVotedBound * (1000000000 : Rat) < legacyBound := by
  decide +kernel

/-- Pure majority vote over three independently decoded 64-bit loader words.
    Returns `some v` when at least two arenas agree on `v`, or `none` (driving
    the canonical voter's `exit(3)` fail-closed refusal) on a 3-way split. -/
def triVoteWord (a b c : Nat) : Option Nat :=
  if a = b then some a
  else if a = c then some a
  else if b = c then some b
  else none

/-- Any single-arena fault (in `code1`, `code2`, or `code3`) is repaired to the
    exact clean word `w`, giving `SDC = 0` for single-arena loader upsets. -/
theorem loader_tri_word_majority_sdc_zero (w corrupt : Nat) :
    triVoteWord corrupt w w = some w ∧
    triVoteWord w corrupt w = some w ∧
    triVoteWord w w corrupt = some w := by
  refine ⟨?_, ?_, ?_⟩
  · unfold triVoteWord
    by_cases h : corrupt = w
    · subst h; simp
    · simp [h]
  · unfold triVoteWord
    by_cases h : w = corrupt
    · subst h; simp
    · simp [h]
  · unfold triVoteWord
    simp

/-- A three-way split where all three arenas pairwise disagree never emits a
    silent value: `triVoteWord` returns `none`, matching `TMRVoter`'s `exit(3)`. -/
theorem loader_tri_word_split_refused (a b c : Nat)
    (hab : a ≠ b) (hac : a ≠ c) (hbc : b ≠ c) :
    triVoteWord a b c = none := by
  simp [triVoteWord, hab, hac, hbc]

/-- Triplicated header descriptor `(magic, main, nw, nd, tot_instrs)`. -/
structure BootHeader where
  magic : Nat
  mainWord : Nat
  nw : Nat
  nd : Nat
  totInstrs : Nat
deriving DecidableEq, Repr

def voteHeader (h0 h1 h2 : BootHeader) : Option BootHeader :=
  match triVoteWord h0.magic h1.magic h2.magic,
        triVoteWord h0.mainWord h1.mainWord h2.mainWord,
        triVoteWord h0.nw h1.nw h2.nw,
        triVoteWord h0.nd h1.nd h2.nd,
        triVoteWord h0.totInstrs h1.totInstrs h2.totInstrs with
  | some m, some mw, some nw, some nd, some ti =>
      some ⟨m, mw, nw, nd, ti⟩
  | _, _, _, _, _ => none

theorem bootHeader_single_arena_fault_sdc_zero (clean corrupt : BootHeader) :
    voteHeader corrupt clean clean = some clean ∧
    voteHeader clean corrupt clean = some clean ∧
    voteHeader clean clean corrupt = some clean := by
  have hm := loader_tri_word_majority_sdc_zero clean.magic corrupt.magic
  have hw := loader_tri_word_majority_sdc_zero clean.mainWord corrupt.mainWord
  have hnw := loader_tri_word_majority_sdc_zero clean.nw corrupt.nw
  have hnd := loader_tri_word_majority_sdc_zero clean.nd corrupt.nd
  have hti := loader_tri_word_majority_sdc_zero clean.totInstrs corrupt.totInstrs
  refine ⟨?_, ?_, ?_⟩
  · simp [voteHeader, hm.1, hw.1, hnw.1, hnd.1, hti.1]
  · simp [voteHeader, hm.2.1, hw.2.1, hnw.2.1, hnd.2.1, hti.2.1]
  · simp [voteHeader, hm.2.2, hw.2.2, hnw.2.2, hnd.2.2, hti.2.2]

end TMRBootLoader
