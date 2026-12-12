<!-- docs:meta
topic_id: repo.docs.decisions.adr-037-reversible-counterfactual-calculus
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.decisions.adr-037-reversible-counterfactual-calculus
-->

# ADR-037: `SC_rev` — First-Class Reversible Computations, Zero-Divisor Algebraic Non-Interference, and `O(1)` Counterfactual Calculus

- **Status:** **Accepted — Founder Rulings 1, 2, 3 Ratified; Map-Aligned Specification Complete** (2026-12-11)
- **Authors / Deciders:** Demetrios Chiuratto Agourakis
- **Builds On / Interacts With:**
  - ADR-004 (Capacity guards over silent corruption)
  - ADR-006 / ADR-030 (Self-hosting fixed-point trust anchor & `gen2 == gen3` generation chain)
  - ADR-008 / ADR-009 (Single semantic clock & verified foreign reference oracles)
  - ADR-016 (Epistemic merge and provenance)
  - ADR-017 (IR memory effects)
  - ADR-021 / ADR-022 (FPGA backend oracle stack & U250 kernel IR)
  - ADR-025 (Epistemic decisions: flip budgets, attribution, and value of remeasuring)
  - ADR-026 (Phase arenas for Madaros self-compilation & 2026-11-09 field resolution amendment)
  - ADR-031 (`Stage0` freeze policy & deterministic `f64` representation)
  - ADR-032 (Sounio Core `SC` — graph IR, `Core Lint`, Amendment `A1.1–A1.4` proved zeros `Zd`/`Zc` & `ObsKey`)
  - ADR-033 (Single elaborator, specialization on SC, bound epistemic contracts & `Undecided-u` coverage rule)
  - ADR-034 (Chong–Mori partial-overlap Knowledge fusion with observation identity)
  - `self-hosted/check/check.sio` (`Revivable<T>`, `E206`, `E131..E134`, `E341..E349, E354`, `E355..E359`)
- **Evidence Convention:** Claims below strictly separate **OBSERVED** (seen in a run/CI/Slurm receipt), **ESTABLISHED** (proved or measured with a stated model), and **NOT ESTABLISHED** (open obligations in Stations `R3–R5`).

---

## 1. Context & Empirical Motivation

Programming languages fail along a structural fault line whenever software governs living systems, adaptive clinical interventions, or forensic audit trails:

1. **Imperative & Proof-Carrying Languages Erase History and Axioms at Runtime (Landauer Erasure):**
   Traditional systems (`C`, `Rust`, `Lean`, `CompCert`) overwrite registers destructively ($\Delta I > k_B T \ln 2$). Once a clinical agent or physiological ODE advances to Day 21, recovering its exact Day-4 latent state to evaluate *"what would have happened if we lowered the dose before renal decline?"* requires either storing an $O(T)$-sized tape of full state snapshots or integrating backward in IEEE-754 floating-point, where non-bijective rounding errors amplify exponentially along stiff manifolds (e.g., tacrolimus $R_{B:P}=15$ or autocatalytic polyester hydrolysis).
2. **Existing Probabilistic & Reversible Languages Split the Two Halves:**
   - Reversible languages (`Janus`, `R-Core`, `Theseus`) synthesize syntax-directed inverses cleanly, but remain detached from floating-point scientific physics, GPU SIMD/SIMT PTX synthesis, non-associative annihilators, and epistemic clinical safety bounds.
   - Meanwhile, Madaros **already contains disconnected halves** that `SC_rev` unifies inside Sounio Core (`SC`):
     - **`Revivable<T>` (`self-hosted/parser/ast.sio:920`, `self-hosted/check/check.sio:3850, 32760`):** enforces `with ZD, Temporal` (`E206`), paired with `TransitionPlan<T>` / `observe_transition` / `rollback_transition` (`E131..E134`, `check.sio:40516, 40586`), **but previously erased `Revivable<T>` directly to `T`** and relied on a global snapshot buffer (`REV_PRE`) in `stdlib/epistemic/revivable.sio` without proving bijectivity or synthesizing zero-tape inverses.
     - **Zero-Divisor Algebraic Non-Interference (`E341..E349, E354`):** compiles and statically certifies that adaptive/episodic dynamics in sedenion (`16D`) or pathion (`32D`, 3-tier continuum memory `E354`) annihilator fibers share the same physical array while causing **exact zero leakage** into protected clinical/base coordinates (`GLOBAL_MAX_BASE_LEAK = 0`).
     - **Verified Hardware Evidence (`OBSERVED`, 2026-12-11):**
       - **$10^9$ Steps on NVIDIA GB10 (`PR #3926`):** Pure-Sounio dynamic PTX executes $6.4 \times 10^{10}$ forward + $6.4 \times 10^{10}$ inverse steps in **`34.8 KiB` VRAM**, proving diffusive stability ($H_{\text{rms}} = 0.4771$ vs achiral $1.0001$), zero base leakage, and **`32/32` exact initial-state recovery** (`seed_diff = 0`).
       - **$10^8$ Steps in 32D Pathions (`PR #3931`):** $4.096 \times 10^{11}$ `i64` coordinate updates across 3 separated timescales ($H = 0.478 / 0.356 / 0.220$), `0`-bit diff across **`x86_64 == aarch64 == RTX A5000 sm_86 == Grace Blackwell GB10 sm_121`**.
       - **6-Step Reversible Clinical Decision Replay & Tamper Sensitivity (`Slurm 37942, 37945, 37962, 37963`):** Replaying forward/backward decisions (`REFUSE -> ACCEPT -> REFUSE`) recovered `16/16` words at every boundary (`96/96` `i64` words) and exposed silent clinical-log tampering (`[21, 23] -> [20, 23]`) where medical verdict bytes stayed identical while the dark fiber diverged — *and* exposed the **$2^{17} = 131{,}072$ sub-quantum fixed-point deadband** causing adjacent-day endpoint collisions when raw `eta = low` was left unscaled.
       - **Pareto 4D Biomaterials × CYP3A4 (`PR #3932`, `1,048,576` trajectories):** Coupled nonlinear `f64` RK4/SDIRK mechanics executed with **0-ULP parity** (`sm_89 == GB10 sm_121`) via explicit IEEE-754 `.rn.f64` PTX (no FMA contraction).

Until `ADR-037`, every bidirectional kernel (`_i64` / `_inverse_i64` and `pireus_1b_fwd` / `pireus_1b_rev`) had to be hand-written twice and manually kept consistent via external scripts (`generate.py`, `emit_boxkite_ptx.py`), with no compiler-level proof that forward and inverse are mathematical mutual inverses.

---

## 2. Core Decision

Extend **Sounio Core (`SC`, ADR-032)** with a statically verified **Reversible & Counterfactual Calculus (`SC_rev`)** as a first-class compiler feature rather than a library convention:

1. **Syntax:** Introduce `reversible fn`, `kernel reversible fn`, explicit adjoint invocation `invert f(...)`, disjoint-place swap `swap(&!a, &!b)`, Janus-style guarded conditionals `if cond { S1 } else { S2 } [ensure post_cond]`, bounded reversible loops `for i in lo..hi`, pure quantum lifting `qlift_rn(expr_f64, scale_i64)`, biological irrevocability control `seal_irrevocable` / `rollback_revivable`, and first-class Judea Pearl Rung-3 execution `counterfactual { ... }`.
2. **Compiler-Certified Bijectivity (`E355..E359`):** Reject Landauer erasure, self-aliasing shears, unguarded predicate-mutating branch joins, lossy `f64` target mutation, non-deterministic FMA contraction in pure-reading RHS evaluators, and post-necrosis live rollbacks at typecheck time.
3. **Zero-Tape Syntactic Adjoint Elaboration:** Every well-typed `reversible fn f` compiles inside Madaros's AST/SC elaborator into both forward IR `f` and its exact operational inverse `f^{-1}` (`invert f`), eliminating dual hand-maintained PTX/CPU codepaths and guaranteeing `f^{-1}(f(s, u), u) \equiv s` bit-for-bit in `O(1)` memory.
4. **Dissipative, Epistemic & Governance Bridge:** Nonlinear physiological dynamics (`f64` pharmacokinetics, polymer hydrolysis, CYP3A4 saturation) execute reversibly via the **Disjoint-Footprint Lifting Theorem**, **Liouville Zero-Divisor Closure**, **Biological `Temporal` Horizons**, and **`ADR-032` / `ADR-025` / `ADR-034` epistemic contracts**.

---

## 3. Surface Grammar & Core Constructs

```ebnf
rev_fn_decl  ::= ["pub"] ["kernel"] "reversible" "fn" ident "(" params ")"
                 ["->" rev_ret] ["with" effect_row] block

rev_stmt     ::= place "+=" pure_expr
               | place "-=" pure_expr
               | place "^=" pure_expr
               | "swap" "(" "&!" place "," "&!" place ")"
               | ["call"] ident "(" args ")"
               | "invert" ident "(" args ")"
               | "if" pure_expr block ["else" block] ["ensure" pure_expr]
               | "for" ident "in" pure_expr ".." pure_expr block
               | "unlet" pat ":" ty "=" pure_expr     // requires proved cancellation zero Zc/Zd
               | "counterfactual" "{" cf_spec "}"

cf_spec      ::= "state" ":" "&!" rev_place ","
                 "step" ":" fn_path ","
                 "observed" ":" slice_expr ","
                 "intervention" ":" slice_expr ","
                 "from" ":" pure_expr ","
                 "horizon" ":" pure_expr ","
                 "probe" ":" closure_or_fn
```

### Canonical Example (Replacing Dual CPU/PTX Boilerplate)
```sounio
kernel reversible fn pathion_clinical_step(
    s: &! [i64; 32],
    obs_drive: i64,        // packed above 2^17 lifting deadband via qlift_rn
    obs_eta: i64,
    phase: i64,
) with Mut, ZD, Temporal, Div, Panic {
    // 1. Disjoint clinical base injection vs zero-divisor dark fiber:
    //    E344/E354 statically certify Readout(s) annihilates dark-fiber terms.
    s[6]  += obs_drive + obs_eta
    s[15] += obs_drive - obs_eta

    // 2. Nonlinear biological or Cayley-Dickson cross-shear on disjoint axes:
    //    g(s) reads ONLY axes {0, 1, 2, 3, 6, 15} and mutates ONLY {4, 13}.
    //    No branch mutates `phase`, so `ensure (phase & 1) == 0` is auto-inferred (Ruling 1).
    let shear = nonlinear_cyp3a4_cross_shear(s[0], s[1], s[6], s[15])
    if (phase & 1) == 0 {
        s[4]  += shear
        s[13] += shear
    } else {
        s[4]  -= shear
        s[13] += shear
    }

    // 3. Predicate-mutating branch MUST carry explicit postfix `ensure` (Ruling 1 / E357):
    if s[14] > 400 {
        s[15] += 1024
        s[14] += 1
    } else {
        s[15] -= 512
        s[14] -= 1
    } ensure (s[14] > 401 || (s[14] <= 399 && s[14] > -999999600))

    // 4. Affine disjoint loop coupling (`gcd(2, 2) = 2` does not divide `1 - 0`, Ruling 2):
    for k in 1..4 {
        s[2 * k] += (s[2 * k + 1] >> 2) ^ (phase * 17)
    }

    // 5. Reversible subroutine invocation (auto-inverted as `invert rational_so4_lift_even`)
    rational_so4_lift_even(&!s)
}

// Automatically synthesized by Madaros with ZERO hand-written inverse:
// invert pathion_clinical_step(&!s, obs_drive, obs_eta, phase)
```

---

## 4. Mathematical Theory: Reversibility for Nonlinear & Dissipative Medicine

How can continuous nonlinear pharmacokinetics and irreversible tissue injury coexist with exact integer bijectivity? By separating **four mathematically distinct mechanisms**:

### 4.1 Theorem 1 — Disjoint-Footprint Nonlinear Lifting (`f64` Physics onto Exact Abelian Registers)
Let state $S = (Q_{\text{read}}, Q_{\text{write}}) \in \mathcal{D} \times \mathbb{Z}^k$. Let $g : \mathcal{D} \to \mathbb{Z}$ be **any** pure, deterministic computable function—including non-invertible nonlinear physiological kinetics (Michaelis–Menten CYP3A4 saturation, Hill $E_{\max}$ pharmacodynamics, Pitt autocatalytic hydrolysis, Gibson–Ashby percolation, or chaotic neural-ODE drifts)—evaluated strictly under non-fused IEEE-754 `.rn.f64` rounding semantics (`add.rn.f64`, `mul.rn.f64`, `div.rn.f64`, `sqrt.rn.f64`, FMA disabled) and deterministically quantized via round-to-nearest-even integer `qlift_rn(·, scale)` ($\lfloor \cdot \rceil_{\text{rn}}$).

Consider the Feistel / lifting update:
$$\Phi_g(q_r, q_w) = \big(q_r,\ q_w \mathrel{\oplus} g(q_r)\big), \qquad \oplus \in \{+,\ -,\ \operatorname{XOR}\}$$
Because $q_r$ is **unmodified** in $\Phi_g$, $g(q_r)$ computes the exact same integer bit pattern during forward execution and backward inversion, **even when $g$ itself is many-to-one, smooth, stiff, or chaotic**:
$$\Phi_g^{-1}(q_r', q_w') = \big(q_r',\ q_w' \mathrel{\oplus}^{-1} g(q_r')\big) = (q_r, q_w) \quad \text{(bit-exact across } \mathbb{Z}_{2^{64}}\text{)}$$
Any coupled dynamical system composed into alternating disjoint partitions (Störmer–Verlet, alternating $SO(4,\mathbb{Q})$ lifting chains, or multi-stage operator splitting on conjugate integer picomolar/femtogram accumulators) forms a **composition of exact bijections** requiring **0 bits of history tape**.

### 4.2 Theorem 2 — Liouville–Zero-Divisor Dissipative Closure (Eliminating the Volume-Contraction Objection)
In continuous physiology, clearance ($\text{CL}\cdot C$) and polymer hydrolysis contract trajectories onto attractors ($\nabla \cdot F < 0$), making the unextended ODE non-injective. `SC_rev` resolves this without entropy leakage by enforcing **Closed Liouville Conservativity**:
1. **Conserved Pool Accounting:** Any mass leaving blood/organ compartments enters explicit conjugate sink accumulators (`M_elim_hepatic`, `M_elim_renal`, `C_cleared`), matching `PR #3925`'s $\varepsilon_{\text{3pool}} \le 2.14 \times 10^{-14}$ exact closure.
2. **Entropy & Sensor Residual Routing to $\text{Ann}_R(P_*)$:** Contraction noise, truncation residuals, and high-resolution sensor readings $u$ are routed along the right annihilator subspace $\text{Ann}_R(P_*)$ of a fixed Cayley–Dickson zero-divisor projector (`16D` sedenions or `32D` pathions).
3. **Static Non-Interference (`E344` / `E354`):** Compiler verification proves $\Pi_{\text{clin}}(\delta x_{\text{dark}}) \equiv 0$, guaranteeing that reversible entropy-carrying dark fibers **cannot** alter clinical verdicts, dosing thresholds, or safety gates.

### 4.3 Theorem 3 — Super-Quantum Observation Injection (Eliminating Endpoint Deadband Collisions)
Empirical testing on L4 (`OBSERVED`, `Slurm 37962, 37963`) established that fixed-point PTX shears with denominator $2^{17} = 131{,}072$ exhibit a **sub-quantum rounding deadband** when raw unit clinical increments ($\Delta \eta = 1$) fall below $2^{17}$, causing adjacent historical steps (Day 4 vs Day 5) to collide modulo shear quantization.

Accordingly, `SC_rev` mandates super-quantum scaling via `qlift_rn(expr_f64, scale)` (with $|\Delta\eta_{\min}| \cdot K_{\min} \ge 2^{17}$) and dual-bound packing (both lower and upper measurement bounds injected above the quantization grain, with low-bit residue exciting the cross-shear mask). *Honest Information-Theoretic Limit:* Because an active reversible state has finite capacity $B$ bits (e.g., $B = 512$ bits across 8 active sedenion `i64` words), unique inversion of arbitrary unrestricted histories of length $T$ requires storing a compressed syndrome trace once $H(\text{history}) > B$; within a bounded single-fault or multi-tier algebraic neighborhood, scaling above $2^{17}$ maximizes code distance $d_{\min}$ inside $O(1)$ space.

### 4.4 Dual Time Semantics (`Causal-Bijective` vs `Temporal-Biological`)
Reversibility means two fundamentally different things for **computation** vs **a living organism**:
- **Algebraic Time (`invert`, `counterfactual`):** Always valid across any well-typed `reversible fn` step, permitting exact *in silico* abduction to states before tissue injury.
- **Biological `Temporal` Irreversibility (`E359`):** `Revivable<T>` carries a monotonic biological frontier predicate `seal_irrevocable` (e.g., $\text{pH}_{\min} < 4.0$ necrosis or $E_{\text{total}} < E_{\text{crit}}$ percolation collapse). Once sealed, **live clinical `rollback_revivable` / `rollback_transition` is refused (`E359`)**, whereas **`counterfactual` simulation** rewinds an isolated *in silico* working copy to synthesize the preventative regimen before the tipping point.

---

## 5. Static Typing, Effects, & Landauer Diagnostic Contract (`E355..E359`)

Every statement inside a `reversible fn` is typed under a footprint environment computing exact read/write path sets $\mathcal{R}(e), \mathcal{W}(s)$:

| Code | Name | Static Condition Checked in `self-hosted/check/check.sio` | Rationale |
|---|---|---|---|
| **`E355`** | **Landauer Erasure** | Plain assignment `p = e`, `*=`/`/=`/`%=`, non-reversible mutating call on reversible state, or exiting scope with a live linear `Revivable<T>` handle whose value is not statically `Zd`/`Zc` (`ADR-032 A1.1`) or explicitly `unlet`'d to zero. | Destroying an arbitrary state erases $\ge k_B T \ln 2$ of information and breaks bijectivity. |
| **`E356`** | **Self-Aliasing Shear** | In `p += g`, `p -= g`, `p ^= g`, `swap(&!a, &!b)`, or multi-ref reversible call: $\mathcal{W}(p) \cap \mathcal{R}(g) \neq \emptyset$ (including conservative alias over struct fields, array indices failing Ruling 2 affine disjointness, or multiple `&!` borrows to aliasing places). | If RHS depends on the mutated location (e.g. `s[4] += f(s[4])`), subtraction on `invert` computes $g(s_4') \neq g(s_4)$. |
| **`E357`** | **Asymmetric Conditional / Loop Join** | `if c { S1 } else { S2 }` where $\mathcal{W}(S_1 \cup S_2) \cap \mathcal{R}(c) \neq \emptyset$ without explicit `ensure q`, OR explicit `ensure q` is itself invalidated or fails branch separation; `for i in lo..hi` mutating `lo`/`hi` or using `break`/`continue`/`return`. | On backward traversal (`invert`), `q` selects which branch's inverse runs (`c`/`!c` symmetric with Janus). |
| **`E358`** | **Lossy Target or Contracted Float RHS / Non-Reversible Adjoint** | (a) Mutating `f64`/`f32` via `+=`/`-=`/`^=` (only `swap(&!a, &!b)` is bit-preserving on floats), OR (b) calling FMA-contracted (`GPU_FMA_UNSAFE`) or impure ops inside pure RHS `g`, OR (c) invoking `invert f` / `counterfactual { step: f, ... }` on a non-`reversible fn`. | Target accumulators must form an exact Abelian group (`i64`, `i128`, `u64`, fixed-point units); RHS `g` must match word-for-word on CPU and GPU. |
| **`E359`** | **Temporal Irreversibility Seal Violation** | Calling live `rollback_revivable` / `rollback_transition` after `seal_irrevocable` has been triggered along the control-flow path outside a `counterfactual { ... }` block. | Biology cannot un-necrose tissue; computation can only rewind *in silico* to explain or prevent the event. |

---

## 6. Syntactic Adjoint Elaboration ($\mathcal{I}\llbracket \cdot \rrbracket$) & Dual PTX Codegen

When lowering or checking a `reversible fn f(params) -> body`, Madaros elaborates the body into canonical `SC_rev` statements and applies the deterministic syntactic adjoint functor $\mathcal{I}$:

$$
\begin{aligned}
\mathcal{I}\llbracket S_1 ;\ S_2 \rrbracket &= \mathcal{I}\llbracket S_2 \rrbracket ;\ \mathcal{I}\llbracket S_1 \rrbracket \\
\mathcal{I}\llbracket p \mathrel{+}= g \rrbracket &= p \mathrel{-}= g \\
\mathcal{I}\llbracket p \mathrel{-}= g \rrbracket &= p \mathrel{+}= g \\
\mathcal{I}\llbracket p \mathrel{\wedge}= g \rrbracket &= p \mathrel{\wedge}= g \\
\mathcal{I}\llbracket \text{swap}(a, b) \rrbracket &= \text{swap}(a, b) \\
\mathcal{I}\llbracket \text{call } h(\bar{x}) \rrbracket &= \text{invert } h(\bar{x}) \\
\mathcal{I}\llbracket \text{invert } h(\bar{x}) \rrbracket &= \text{call } h(\bar{x}) \\
\mathcal{I}\llbracket \text{if } c\ \{ S_1 \}\ \text{else}\ \{ S_2 \}\ \text{ensure } q \rrbracket &= \text{if } q\ \{ \mathcal{I}\llbracket S_1 \rrbracket \}\ \text{else}\ \{ \mathcal{I}\llbracket S_2 \rrbracket \}\ \text{ensure } c \\
\mathcal{I}\llbracket \text{for } k \in a..b\ \{ S \} \rrbracket &= \text{for } k \in (b-1)\text{ downto } a\ \{ \mathcal{I}\llbracket S \rrbracket \}
\end{aligned}
$$

### 6.1 Compiler Synthesis Rules
1. **CPU Targets (`x86_64-linux`, `aarch64-linux`):** Every `reversible fn f` emits two resolved symbols in IR/native codegen (`f` and the synthesized `$rev_inv$f` lowered from AST/SC adjoint elaboration) using wrapping 64-bit two's-complement group arithmetic, sharing common pure RHS helpers without modifying `struct FnDef` (`self-hosted/parser/ast.sio:1181`) so `lean.sio` remains 100% compatible.
2. **GPU Kernel Targets (`kernel reversible fn` -> CUDA PTX, Station R3):**
   - `self-hosted/native/` compiles the body once to structured PTX IR using strictly `.rn.f64` IEEE-754 operations (no `fma.rn.f64`) for pure biological RHS subexpressions and `add.s64`/`sub.s64`/`xor.b64` for state updates, emitting **both PTX entrypoints (`f_fwd` and `f_inv`) inside one PTX module**, eliminating all Python text generators.

---

## 7. Pearl Rung-3 Individual Counterfactual Calculus (`counterfactual`)

Given terminal patient/device state $S_T$ (`O(1)` bytes—`128 B` sedenion or `256 B` 32D pathion), **zero intermediate snapshots**, the chronological observation slice $U = [u_0, \dots, u_{T-1}]$, and an alternative counterfactual clinical regimen $U' = [u'_0, \dots, u'_{T-1}]$ applied from `from: k` to `horizon: H`, the `counterfactual` primitive executes **four exact atomic phases**:

1. **Abduction ($\text{Invert}[H \to k]$):** Execute $\mathcal{I}\llbracket \text{step} \rrbracket(S, u_t, t)$ for $t = H-1$ down to $k$, driving $S_H \mapsto S_k$ in place (`0`-bit error).
2. **Action ($\text{Forward'}[k \to H]$):** Apply intervened regimen $\text{step}(S, u'_t, t)$ for $t = k$ up to $H-1$, producing individual counterfactual endpoint $S_H^{\text{cf}}$.
3. **Prediction / Readout ($\text{Probe}$):** Evaluate `probe(&S_H^cf)` via protected readout $\Pi_{\text{clin}}$ (guaranteed non-interfering by `E344` / `E354`).
4. **Restoration ($\text{Invert'}[H \to k] ;\ \text{Forward}[k \to H]$):** Uncompute the counterfactual branch $S_H^{\text{cf}} \mapsto S_k$ using $U'_{k..H-1}$, then replay observed history $U_{k..H-1}$ back to $S_H$ (**bit-exact restoration** of the ambient patient state, immune to `E359` because ambient state is restored identically).

```
  Observed Patient:    S_0 ---u_0..u_{k-1}---> S_k ---u_k..u_{H-1}---> S_H  [128-256 B stored]
                                                ^                       |
                        (1) Invert(u_{H-1}..u_k)|                       v
                                                +----[Abduction O(1)]---+
                                                |
                        (2) Fwd(u'_k..u'_{H-1}) +---> S_H^cf  ---> (3) Probe Outcome
                                                ^                       |
                        (4) Uncompute & Replay  +-----------------------+  => S_H bit-exact!
```

### Clinical Translation Witness (`adr037_reversible_counterfactual_clinical.sio`)
When a simulated patient crosses toxic exposure under $1.200\text{ mg/day}$ by Day 7 (`obs_day7_peak >= 1,500,000`) and hits `seal_irrevocable(&!patient)`:
- Live `rollback_revivable(&!patient)` is **refused at compile time (`E359`)**;
- **`counterfactual`** rewinds from Day 7 to Day 1 in $O(1)$ space, substitutes the `PLGA 90:10 0.300 mg/day` regimen discovered in `PR #3932`, evaluates `probe_central_peak` (`cf_day7_peak < 800,000`, `SAFE`), and restores all `16/16` Day-7 words bit-exact.

---

## 8. Formal Lean 4 Proof Obligations (`formal/lean4/reversible/`)

Mirroring `ADR-032 §Decision 5`, acceptance requires mechanized Lean 4 theorems (verified via `AxiomReport.lean` with `#print axioms` $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$ and zero `sorryAx`) covering the `SC_rev` core calculus:

1. **Theorem 1 (`sc_rev_bijection` — Syntactic Inversion Soundness):**
   For every well-typed statement $\Gamma;\ \Delta;\ \pi \vdash_{\text{rev}} S \dashv \Gamma';\ \Delta'$ satisfying `E355..E358` and every store $\sigma$, $\llbracket S \rrbracket(\sigma) = \text{ok}(\sigma') \implies \llbracket \mathcal{I}\llbracket S \rrbracket \rrbracket(\sigma') = \text{ok}(\sigma)$ (with affine index congruence check proved sound in $\mathbb{Z}$).
2. **Theorem 2 (`counterfactual_store_preservation` — Frame & Restoration Soundness):**
   A `counterfactual` block whose `probe` returns cleanly leaves every bit of ambient store $\sigma_{\text{patient}}$ equal to its pre-block value ($\sigma^{\text{after}} = \sigma$).
3. **Theorem 3 (`zd_clinical_noninterference` — Zero-Divisor Non-Interference):**
   If mutation footprints lie in $\text{Ann}_R(P_*)$, then $\Pi_{\text{clin}}(\sigma + \delta_{\text{dark}}) = \Pi_{\text{clin}}(\sigma)$ for all $\delta_{\text{dark}} \in \text{Ann}_R(P_*)$.
4. **Theorem 4 (`qlift_rn_determinism` — Disjoint-Footprint Lifting Soundness):**
   Deterministic `g` under IEEE-754 `.rn.f64` implies exact Feistel inversion regardless of injectivity/smoothness of `g`.
5. **Theorem 5 (`temporal_seal_monotone` — Biological Seal Monotonicity & `E359` Soundness):**
   Once `seal_irrevocable` holds, no live transition reduces the seal latch (`seal' >= seal`), and `E359` refuses every non-counterfactual rollback.

---

## 9. Falsifiable Migration Plan (Stations R0–R5)

| Station | Scope & Artifact | Status (2026-12-11) | Falsifiable Exit Criterion |
|---|---|---|---|
| **R0 — Spec & Registry** | Canonicalize ADR-037 into `docs/decisions/adr-037-reversible-counterfactual-calculus.md` + `README.md` | **OBSERVED** (`04634cc6c`, awaiting doc sync) | `check_docs_registry.sh` PASS |
| **R1 — Lexer, Parser & `SC_rev` Check (`E355..E359`)** | `reversible fn`, `invert`, `swap`, `if ... ensure ...`, affine index & Landauer checker in `check.sio` | **OBSERVED** (`04634cc6c` local + `r770` Slurm verification in flight) | Positive witness (`adr037_reversible_counterfactual_clinical.sio`) + **5 `compile-fail` witnesses (`E355..E359`)** refused BEFORE codegen |
| **R2 — AST/SC Adjoint Synthesis (`invert`)** | Synthesize `$rev_inv$` on CPU (`x86_64` + `aarch64`); delete duplicate inverse boilerplate | **OBSERVED** (`04634cc6c`: `100,000`-step roundtrip + `96/96` 6-step replay + `1/24` Day-4 localization + `counterfactual`) | `invert f(f(x)) == x` across $10^5$–$10^7$ seeds + `gen2 == gen3` fixed point |
| **R3 — Single-Source Dual PTX Synthesis (`kernel reversible fn`)** | `self-hosted/native/` emits `_fwd` + `_inv` PTX kernels with `.rn.f64` (no FMA) | **NOT ESTABLISHED** | Replace `generate.py` in `pireus_release_sequence` & reproduce L4 `96/96` recovery without Python |
| **R4 — Lean 4 Proofs** | `formal/lean4/reversible/` (`Bijection.lean`, `Counterfactual.lean`, `ZDNonInterference.lean`) | **NOT ESTABLISHED** | Zero `sorryAx` (`#print axioms` $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$) |
| **R5 — Clinical Counterfactual Showcase (`circ28 × CYP3A4`)** | Pure-Sounio `counterfactual` rewinding 30-day `circ28` + 32D Pathion across `sm_89` + `GB10 sm_121` | **NOT ESTABLISHED** | `O(1)` device abduction & preventative dose synthesis (`0`-ULP L4 == GB10, `E359` refusal after collapse) |

---

## 10. Ratified Design Rulings (Founder Decisions `1-2-3`, 2026-12-11)

1. **Ruling 1 — Disjoint-Predicate Auto-`ensure` (`E357`):**
   - `if c { S1 } else { S2 }` automatically elaborates to `if c { S1 } else { S2 } ensure c` iff the compiler statically proves $\mathcal{W}(S_1 \cup S_2) \cap \mathcal{R}(c) = \emptyset$.
   - Whenever either branch mutates any variable/field/slot read by `c` ($\mathcal{W}(S_1 \cup S_2) \cap \mathcal{R}(c) \neq \emptyset$), an explicit `ensure q` join predicate is **mandatory**; omission or self-invalidation refuses with **`error[E357]`**.
2. **Ruling 2 — Constant + Symbolic Affine Array Footprint Disjointness (`E356`):**
   - Static footprint verification in `check.sio` decides both constant offsets (`s[4] += f(s[6])`) and closed-form linear affine loop index pairs $a\cdot i + b$ vs $c\cdot i + d$ (`a == c && b != d`, or disjoint congruence classes $\gcd(a, c) \nmid (d - b)$, e.g. `s[2*i] += f(s[2*i + 1])`) in $O(1)$ per pair without external SMT. Any unproven dynamic/aliasing pair fails closed with **`error[E356]`**.
3. **Ruling 3 — Exact Abelian Mutation Targets + `qlift_rn` (`E358`):**
   - Reversible group updates (`+=`, `-=`, `^=`) are permitted strictly on exact Abelian integer / modular / integer-backed fixed-point types (`i64`, `i128`, `u64`, fixed-point units); `f64`/`f32` locations allow bit-preserving `swap(&!a, &!b)` only and refuse `+=`/`-=`/`^=` with **`error[E358]`**.
   - First-class pure quantum lifting intrinsic **`qlift_rn(expr_f64, scale_i64) -> i64`** provides deterministic `.rn.f64` (non-FMA) conversion onto exact integer conjugate slots, supporting $\ge 2^{17}$ super-quantum scaling above fixed-point shear deadbands.

---

## 11. Closing the `2026-07-25` Honest Audit Gap of `G10` (`Revivable<T>`)

On `2026-07-25`, a codebase audit of `stdlib/epistemic/revivable.sio:8-35` and `formal/lean4/SounioSurgicalInterventions.lean:282-314` recorded two honest defects in Sounio's pre-`ADR-037` `G10` story:
1. **No algebraic involution exists under left-multiplication by a primitive zero-divisor:** If $P_* \cdot v = 0$ (`isZeroPair primA v`), applying $P_*$ twice gives $P_* \cdot (P_* \cdot v) = 0 \neq v$. Thus the Lean lemma misnamed `revive_inverse_property` (`SounioSurgicalInterventions.lean:299-302`) only proved kernel membership ($\forall v \in \text{Ann}_R(P_*),\ P_* \cdot v = 0$), not invertibility.
2. **Operational copy cheat vs algebraic restoration:** `stdlib/epistemic/revivable.sio:42-96` achieved fp-exact restoration solely by copying `[f64; 16]` verbatim into a static snapshot buffer `REV_PRE`, giving `O(T)`/snapshot exactness with zero temporal proof in Lean.

**How `ADR-037` resolves both gaps cleanly:**
- **Projection vs Group Action Separation:** $\Pi_{\text{clin}} = L_{P_*}$ stays a **singular annihilator projection** certifying non-interference (`E344`/`E354`, G3/G9), whereas time-evolution $\Phi_u$ inside/fibered over $\text{Ann}_R(P_*)$ is a **bijective lifting / $SO(4,\mathbb{Q})$ group action** ($\Phi_u \in \text{Aut}_{\text{lift}}(\mathbb{Z}^d)$, G10) whose inverse is $\Phi_u^{-1} = \mathcal{I}\llbracket \Phi_u \rrbracket$, requiring **no `REV_PRE` copy buffer**.
- **Linear Temporal Upgrade:** `stdlib/epistemic/revivable.sio` is migrated to thin wrappers around `SC_rev` + `seal_irrevocable`/`counterfactual`, and `formal/lean4/reversible/Bijection.lean` establishes actual state inversion (`sc_rev_bijection`) plus temporal seal monotonicity (`temporal_seal_monotone`), retiring the `2026-07-25` over-claim ledger debt.

---

## 12. Integration with `ADR-032` Sounio Core (`SC`) & Amendment `A1` Epistemic Zeros

Per `ADR-032 Decision 1` (`docs/compiler/SC_GRAMMAR_AND_TYPING.md`) and `COMPILER_PLAN_CONSOLIDATED.md §8`:

### 12.1 Bračevac-Style Effect-Graph Adjoint Functor ($\mathcal{I}_G$)
`SC` represents a function body as a directed graph of canonical `(module_id, local_id)` nodes with **data edges** (shared `let`-DAG values), **effect edges** ($v_1 \to_{\text{eff}} v_2 \to_{\text{eff}} \dots \to_{\text{eff}} v_m$ for `Mut`, `ZD`, `Temporal`, `Epistemic`), and **source edges** (`A`, `K`).
- When synthesizing `invert f`, $\mathcal{I}_G$ **reverses the effect-edge chain** ($v_m^{-1} \to_{\text{eff}} \dots \to_{\text{eff}} v_1^{-1}$) while **preserving forward data-DAG sharing** for every pure RHS expression $g(q_r)$ evaluated at each effect node—never duplicating subtrees or breaking SSA sharing.
- Loop/branch join nodes (`IfEnsure`, `ForRange`) invert their control predicates (`if c ... ensure q` $\leftrightarrow$ `if q ... ensure c`) without introducing unstructured CFG jumps.

### 12.2 Formal `SC_rev` Typing & Linear Ownership Rule
Statements inside `reversible fn` satisfy the bidirectional linear-footprint judgement:
$$\Gamma;\ \Delta_{\text{lin}};\ \pi \vdash_{\text{rev}} S \dashv \Gamma';\ \Delta'_{\text{lin}};\ (\mathcal{R}, \mathcal{W}, \varepsilon)$$
Closure of Lane E linear holes (`COMPILER_PLAN_CONSOLIDATED.md:288-307`) inside `SC_rev`:
- Every linear `Revivable<T>` handle in $\Delta_{\text{lin}}$ must be consumed/restored symmetrically across both branches of `if c { S1 } else { S2 } ensure q` (closing single-branch linear leaks) and returned cleanly or disarmed via `unlet` (`E355`), never captured by non-linear closures or dropped on early return.

### 12.3 Interlock with `ADR-032 Amendment A1.1–A1.4` (`Zd`/`Zc` & `ObsKey` Anti-Spoofing)
1. **`unlet` Requires Symbolic `Zc`/`Zd` (`A1.1`, `A1.3`):** `unlet x : τ = e` does **not** emit a runtime float equality check `== 0.0`. The checker must prove `x - e` reduces to coefficient `0` on the `ADR-032 A1.3` rational normal form `normF` via shared identity (`Zc`) or literal scaling (`Zd`). Any unproved subtraction refuses via `E314` / `E355`.
2. **Arithmetic Never Absorbs Provenance (`A1.2`):** Applying $+u_t$ on forward execution and $-u_t$ during `invert` cancels the magnitude to `0` (`Zc`) while **retaining `(u_t, coeff: 0) [released]` in the node's epistemic trace**, keeping a complete audit log of every reading that touched the fiber.
3. **Cryptographic `ObsKey` vs Unreleased `author(...)` Keys (`A1.4`):** Under `SCCore.lean`'s `author_never_releases`, replaying `invert` with an authentic dataset observation (`identity: occurrence(row.key)` with `ObsKey = (sha256, row)`) or `identity: quantity` yields a releasing `Zc` that discharges precision gates (`E314`), whereas replaying with a **manually forged `author(...)` reading or `opaque` (`Unknown`) call never cancels provenance**—turning `A1.4` into a static type-level barrier against retrospective log forgery in counterfactuals.

---

## 13. `Core Lint` + Independent Twin vs. Semantic Refinement (`ADR-032` & `ADR-033`)

Following `ADR-032 Decision 2 & Decision 4` (`SC_GRAMMAR_AND_TYPING.md §6`):

1. **`Core Lint` + Twin Extension (`Well-Formedness Only`):**
   Both the Sounio `Core Lint` pass and its independent twin (OCaml / C++23 oracle) check **syntactic well-formedness** of `SC_rev` nodes after elaboration and every SC→SC optimization pass:
   - Footprints $\mathcal{W}(p) \cap \mathcal{R}(g) = \emptyset$ and affine congruence disjointness (`E356`);
   - Exact Abelian target types for `+=`/`-=`/`^=` (`E358`);
   - Explicit `ensure q` whenever a branch mutates `R(c)` (`E357`);
   - Balanced linear `Revivable<T>` threading (`E355`) and `E359` seal discipline;
   - Symmetric effect-edge chain between `f` and `$rev_inv$f`.
2. **Mandatory Discriminant Witness (`Core Lint` $\neq$ Semantic Bijection):**
   `ADR-032 Decision 4` warns that syntactic well-formedness does *not* prove semantic preservation. Therefore `ADR-037` mandates an explicit negative-control fixture (`adr037_lint_vs_refinement_discriminant`):
   - A deliberately bugged SC→SC pass that corrupts `p += g(r)` into `p -= g(r)` (or flips `+ 1` to `+ 2`, or omits loop-order reversal in $\mathcal{I}$) **MUST PASS `Core Lint`** (types, footprints, effects, and schemas remain valid) and **MUST FAIL the Semantic Bijection / Refinement Check** ($\mathcal{I}\llbracket S\rrbracket(\llbracket S\rrbracket(\sigma)) = \sigma$).
3. **Generic `SC_rev` & Bound Contracts (`ADR-033 Decisions 4, 8, 9, 10`):**
   - Generic reversible algorithms (e.g., `fn lift_step<T: RevGroup>(state: &!T, ...)`) abstract over a compiler-checked trait bound `RevGroup` checked at each `impl` site (`ADR-033 Decision 10`): integer/modular/fixed-point `impl RevGroup` passes; `impl RevGroup for f64` refuses (`E358`) at the `impl` itself.
   - Composable with `PreservesNoK` so generic reversible transforms preserve `Known(∅)` Knightian cleanliness without postponing errors to monomorphization.
   - Any surface construct outside the enabled `SC_rev` migration slices classifies as **`Undecided-u`** (`ADR-033 Decision 8`), preventing unimplemented coverage from masking disagreements.

---

## 14. Unlocking `TransitionPlan<T>`, `ObservedTransition<T>` & `RollbackCertificate<T>`

`docs/audit/MODULAR_PIPE_COVERAGE_MAP_2026-06-01.md:47,57` notes that `TyTransitionPlan` (`IrCommitAlternative`, `ir.sio:353`), `TyObservedTransition` (`IrObserveTransition`, `ir.sio:360`), and `RollbackCertificate<T>` exist in the checker (`check_observe_transition_expr` at `check.sio:40516`, `check_rollback_transition_expr` at `check.sio:40586`, witnessed by `tests/frontend/observe_transition_counterfactual_basic.sio` and `rollback_transition_intervention_basic.sio`), but lacked lower-level runtime execution (`L5/L6`).

`SC_rev` provides the missing concrete runtime representation to unlock `L5 -> L6`:

| Type Surface | Runtime Representation under `SC_rev` | Operational Binding |
|---|---|---|
| **`Revivable<T>`** (`E206`) | `{ payload: T, window_start: i64, window_end: i64, seal_flag: u8, zd_basis_id: u16 }` | Linear/affine capability owning reversible state `T` and monotone `Temporal` seal |
| **`TransitionPlan<T>`** (`E131`) | `{ fwd_fn_ptr: fn(&!T, ...), inv_fn_ptr: fn(&!T, ...), step_budget: i64, seal_guard: fn(&T) -> bool }` | Binds a certified `reversible fn` step and its synthesized `$rev_inv$` dual; non-reversible steps refused (`E358`) |
| **`ObservedTransition<T>`** (`E132`) | `{ pre_digest: u64, post_digest: u64, monitor_verdict: i64, dark_leak_max: i64 }` | Emits checked forward step under `E344`/`E354` non-interference (`IrObserveTransition` `L5+L6`) |
| **`RollbackCertificate<T>`** (`E133/E134`) | `{ recovered_ok: bool, residual_norm: i64, base_leak: i64 }` | Executes synthesized `invert step` on condition of `seal_flag == 0` (`E359` otherwise) — zero snapshot tape |
| **`counterfactual { ... }` (`P`)** | Stack/VRAM isolated scratch clone or in-place rewind + `invert'` + replay -> returns probe result `P` | Works even when `seal_flag == 1`, restoring real patient state identically before returning `P` |

---

## 15. Interlock with `ADR-025` (Flip Budgets) & `ADR-034` (Chong–Mori Fusion)

1. **Longitudinal `ADR-025` Attribution & Multi-Day Value of Remeasuring (EVSI):**
   `ADR-025` computes flip fragility $\varepsilon_{\text{flip}} = \frac{u_s^2}{u_s^2 + (s - t)^2}$ and Euler attribution $w_i$ at a *single* static branch, refusing via the `Refuse` effect when $\varepsilon_{\text{flip}} > \text{budget}$, and pricing candidate assays (`assays { jaffe: 0.2, enzymatic: 0.05 }`).
   By embedding clinical rules inside a `reversible fn` state trajectory, **`counterfactual` turns `ADR-025` temporal**: when Day 7 hits `Refused` (or crosses a toxicity gate), the compiler rewinds to Day $k \in \{1..6\}$ in $O(1)$ space, substitutes an enzymatic assay (`u_SCr = 0.05`) at historical Day $k$, and evaluates $\Delta \varepsilon_{\text{flip}}(k \to T)$—identifying which past measurement day yields the highest Value of Remeasuring to rescue today's clinical admissibility.
2. **`ADR-034` Chong–Mori Uncomputation on Shared Clinical Prefix:**
   When fusing the factual trajectory ($S_0 \to S_k \to S_T$, built from history $U_{0..k-1} \cup U_{k..T-1}$) against a counterfactual branch sharing the identical pre-intervention evidence $U_{0..k-1}$, `ADR-034 §4` warns that naïvely combining their posteriors double-counts $U_{0..k-1}$. In `SC_rev`, the shared prefix's Fisher information accumulator $I_c = I(U_{0..k-1})$ is **literally uncomputed via Abelian subtraction** ($I_{\text{joint}} = I_a + I_b - I_c$) along `invert`, recording the subtracted intervention split `(intervention_from: k)` in downstream `Knowledge` provenance so double-counting is statically impossible.

---

## 16. Precision Ladder (`EISA` / `dd64` / `od256`) & FPGA Spatial Pipelines (`ADR-021/022`)

1. **EFT Lifting Ladder (`COMPILER_PLAN_CONSOLIDATED.md §§5–6`):**
   - `qlift_rn(expr_f64, scale)` is Tier 0 (IEEE-754 `.rn.f64`, zero FMA contraction).
   - For high-stiffness multi-scale physiology exceeding 53-bit significand precision (e.g., `1e-18` molar receptor occupancies coupled to gram polymer matrices), `qlift_dd64(x: Dd64, scale: i64) -> i128` and `qlift_od256(x: Od256, scale: i64) -> i128` extend the pure deterministic quantum-lifting contract across Lane C's double-double (`106-bit`) and oct-double (`424-bit`, verified bit-exact on L4 and GB10—gated on closing the 5-pass `VecSum` renormalization issue noted in `COMPILER_PLAN_CONSOLIDATED.md:259`).
   - All pure RHS evaluators propagate `EISA` `poisoned` (NaN/Inf) and `frail` (catastrophic cancellation) flags (`COMPILER_PLAN_CONSOLIDATED.md:238`), aborting/refusing (`Refuse`) rather than lifting corrupted bits into Abelian registers.
2. **FPGA Reversible Spatial Hardware (`ADR-021 / ADR-022`, Alveo U250):**
   Because every `for i in 0..N` loop inside a `reversible fn` has fixed compile-time bounds (no `break`/`continue`, `E357`) and statically disjoint array read/write banks (`E356`), the `ADR-022` FPGA profile lowers bidirectional reversible kernels to a **symmetric feed-forward / feed-backward spatial dataflow pipeline (`II = 1`, zero BRAM checkpoint tape)**, directly inheriting `ADR-021`'s U250 hardware-oracle parity checks.

---

## 17. Compiler Memory, Bootstrap & Oracle Governance

### 17.1 `Stage0` Freeze & Zero `FnDef` Bloat (`ADR-029`, `ADR-030`, `ADR-031`)
- Per `ADR-032 §Decisions` and `COMPILER_PLAN_CONSOLIDATED.md §9`, **`self-hosted/lean_single.sio` (`Stage0`) NEVER receives `SC_rev`**, and its divergences remain frozen. All `SC_rev` compile-fail/run-pass tests declare `//@ requires: madaros` and are gated by Madaros CI (`scripts/ci/adr037_reversible_calculus_gate.sh`) plus `gen2 == gen3` self-hosting fixed point (`ADR-006`, `ADR-030`).
- AST metadata uses side tables indexed by module/function name (`ast.sio` marker pattern) so `struct FnDef` (`ast.sio:1181`) grows by **`0 bytes`**, protecting `Stage0` SRET layout parity.

### 17.2 `ADR-026` Phase Arenas & the `<= 56 GB` Gen2 Ceiling
To obey `ADR-026` during Madaros self-compilation (`~39.6–56 GB` MaxRSS budget) and `ADR-004` fail-closed capacity guards:
- Checker footprint tables ($\mathcal{R}/\mathcal{W}$ access sets), affine index tuples `(base_arr, coef_i, offset)`, `seal_irrevocable` variable state, and syntactic adjoint AST clones allocate inside a dedicated phase-local **`RevElabArena`** (separate `mmap` backing, **`u32` node/slot handles** instead of upward boxed pointers, explicit fail-closed capacity diagnostic on `u32`/table exhaustion, and `munmap` release immediately at the checker/elaborator → lowerer handoff after emitting `$rev_inv$` symbols).
- All field projections inside reversible statements resolve strictly by owning struct type (`ADR-026 Amendment 2026-11-09`); hash-based or majority-vote field guessing is forbidden.

### 17.3 `ADR-008 / ADR-009` Claim-Oracle Inventory (`claim_oracle_inventory.schema.md`)
No Python script may act as a hard-fail language claim clock (`forbidden_as_claim_oracle`). Every `ADR-037` verification surface enters `claim_oracle_inventory.tsv` with its lawful class:

| Station / Gate ID | `oracle_class` | `foreign_hard_fail` | Authority & Twin Contract |
|---|---|---|---|
| `scripts/ci/adr037_reversible_calculus_gate.sh` | `sounio_native_expected` | `no` | Madaros self-hosted native compilation + `E355..E359` negative controls + `10^5`-step CPU clinical witness |
| `scripts/ci/madaros_gen2_gen3_gate.sh` | `bootstrap_integrity` | `no` | Proves `SC_rev` syntax/checker/lowering passes self-compilation bit-for-bit (`gen2 == gen3`) |
| `formal/lean4/reversible/Bijection.lean` (`lake build`) | `formal_only` | `yes` (`formal`) | Machine-checked kernel proof; `#print axioms` $\subseteq \{\texttt{propext}, \texttt{Quot.sound}\}$ |
| `docs/audit/ADR_037_ORACLES/adr037_rev_oracle.cpp` (R2/R3 twin) | `verified_foreign_reference` | `yes` (`ADR-009`) | Pinned C++23 bit-exact reference (non-FMA `.rn` IEEE-754 + 64-bit two's-complement lifting) |
| `scripts/ci/adr037_ptx_roundtrip_twin.sh` (R3) | `sounio_closed_form_twin` | `no` | Dual Sounio CPU execution vs pure-Sounio L4/GB10 PTX forward/inverse execution (`0`-bit diff) |
| `Core Lint` Sounio vs OCaml/C++23 lint twin (R2+) | `verified_foreign_reference` | `yes` (`ADR-032 D2`) | Disagreement logs an anomaly and fails the build before blaming either side |

---

## 18. Prior Art Attack & Narrow `CANDIDATE` Novelty Record (`N-30`)

Consistent with Sounio's novelty discipline (`ADR-032`, `ADR-033`, `ADR-034`), individual building blocks are **KILLED / Prior Art** in isolation:
- **Reversible imperative languages & inversion:** Janus (Lutz 1986; Yokoyama & Glück 2007), R-Core/R-While (Glück & Kaarsgaard), Theseus (James & Sabry 2014). *KILLED as standalone syntactic inversion.*
- **Space-time checkpointing & reversible AD:** Bennett pebbling (1973/1989), Revolve (Griewank & Walther 2000), Enzyme / Tapenade checkpointing. *KILLED as tape/schedule-based AD (requires $O(\log T)$–$O(T)$ snapshots, whereas `SC_rev` targets strict $O(1)$ without intermediate tape via Disjoint-Footprint Lifting + ZD dark fibers).*
- **Symmetric lifting schemes:** Sweldens wavelets (1996), RevNet (Gomez et al. 2017), symplectic/Verlet integrators, Kidger neural ODEs. *KILLED as numerical schemes.*
- **Causal counterfactual hierarchy:** Pearl Rung-3 SCMs (abduction–action–prediction, 2009). *KILLED as mathematical/statistical formalism without compiler/hardware synthesis.*
- **Non-interference via types:** Denning lattice IFC, Volpano–Smith–Irvine (1996). *KILLED as software IFC without non-associative zero-divisor algebraic annihilators.*

**Candidate Novelty Ledger Entry (`N-30`, Status: `CANDIDATE` — attack against prior art before any publication claim):**
> *No compiler is known to synthesize dual CPU and non-FMA `.rn.f64` GPU PTX kernels from a single `reversible fn` source inside an epistemic typed core where: (1) nonlinear dissipative `f64` physics is lifted onto disjoint exact Abelian registers guarded by `O(1)` affine congruence checks (`E356`), (2) history/entropy compression runs in Cayley–Dickson right-annihilator subspaces with statically zero clinical readout leakage (`E344`/`E354`), (3) uncomputation and tamper verification interlock with symbolic cancellation zeros and unforgeable `ObsKey` dataset identities (`ADR-032 A1.1–A1.4`), and (4) biological irreversibility seals (`E359`) force live rollbacks to fail closed while routing Pearl Rung-3 `counterfactual` execution into isolated `O(1)`-memory abduction-intervention-restoration.*
