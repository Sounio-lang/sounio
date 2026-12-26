<!-- docs:meta
topic_id: repo.docs.compiler.sc-generic-p1-negatives-proposal
authority: repo_only
audience: contributors
last_validated: 2026-12-25
validated_by: muse (Mac; lane P3 measured here, surface gate authoritative on t560)
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-generic-p1-negatives-proposal
-->

# SC generic P1 — mapping of the 9 witnesses and proposed negatives (pre-E13)

Scope: corpus mapping and proposals only. The generic SC grammar and its
Lean extension (E11/E12, owned by t560) have landed since the first draft
of this file ([SC grammar](SC_GRAMMAR_AND_TYPING.md) §7, `SCCore.Generic`,
`tests/sc_generic/`); this file does **not** redefine them, does **not**
start E13, and creates no `.sio` fixture and no gate wiring. Proposed file
names below are names for a future E13 to create, not files in this tree.
Authority: [ADR-033](../decisions/adr-033-sc-elaboration-and-specialization.md)
decisions 8–10 and §“Grammar and Lean extension”, plus the Mac map in
[SC_GENERIC_P1_MAC_WITNESS_MAP.md](SC_GENERIC_P1_MAC_WITNESS_MAP.md).

E315 as implemented today (OBSERVED): a type argument that does not
implement a trait bound of the callee's type parameter is refused at the
call site, once per unsatisfied bound, with arguments matched to
parameters **by name** in the check lane
(`checker_check_instantiation_bounds_inplace`, `self-hosted/check/check.sio:9191`)
and by template parameter order in the specializer
(`spec_check_instance_bounds`, `self-hosted/check/specializer.sio:2136`,
message at 2160). A caller's own type parameter satisfies the bound only
when it declares the same bound (`docs/llm-guide/error-catalog.md` E315).
ADR-033 requires the future lint to re-check exactly these obligations on
every explicit type application in elaborated SC, so each negative below
names its obligation as
`Obl(callee, param, arg, trait, call-site, defining-module)`. Coincidence
criterion for every row: elaborator E315 set = lint E315 set on the
elaborated SC (agreement layer (a)), and the positive control still passes
layers (a)–(c).

## 1. The 9 P1 witnesses mapped to `tests/generic_body_check/s3b_*`

The canonical P1 witness list is now `tests/sc_generic/` (G0/G1 ids,
landed with the §7 grammar); `P1-1…P1-9` below remain local **surface**
labels by construct, with the closest canonical SC counterpart named per
row (file names observed 2026-12-25). Gate expectations are from
`scripts/ci/generic_body_check_gate.sh`, not re-measured on this Mac.

| P1 label | Grammar construct (decision 9.1) | Surface counterpart | SC counterpart (`tests/sc_generic/`) | Verdict today |
|---|---|---|---|---|
| P1-1 | Item-level type abstraction + explicit type application (turbofish) | `s3b_infer_main.sio` (`identity::<i64>(1)`) / `s3b_infer_mod.sio` | `G0_forward_*` family (Abstract/Apply) | Accept, `W5_INFERRED_CALL_OK` |
| P1-2 | Implicit argument solved as metavariable, explicit in SC | `s3b_infer_main.sio` (`identity(7)`, inferred from literal) | None — §7 solves metavariables upstream (decision 3); SC sees only explicit application | Accept (same run) |
| P1-3 | Nested type application `Outer<T>[Inner<T>]` | `s3b_nested_main.sio` / `s3b_nested_mod.sio` | `G0_nested` | Accept, `W4_NESTED_GENERIC_FIELD_OK` |
| P1-4 | Bound obligation discharged | `s3b_bound_valid.sio` (`needs(7)`, `Shape for i64` present) | `G0_bound_ok` | Accept, `GBC_BOUND_VALID_RAN` |
| P1-5 | Bound obligation refused | `s3b_bound_broken.sio` (same call, no impl) | `G0_bound_absent` (also `G0_bound_pair`, `G0_missing`, `G0_later_argument`, `G0_rigid_evidence`) | Refuse E315 at `s3b_bound_broken::user` — the only E315 negative in the surface corpus |
| P1-6 | Bound through borrowed parameter `&T` / `&!T` | `s3b_borrowed_bound.sio` (`x.area()` on `&T`, `&!T`) | None — the wire grammar has no borrows; surface-only shape | Accept, `S3B_BORROWED_BOUND_OK`; no negative |
| P1-7 | Type application at a qualified callee, module carried by the item (decision 7) | `s3b_qual_main.sio` / `s3b_qual_mid.sio` (`s3b_qual_helper::identity(7)`) / `s3b_qual_helper.sio` | None — the wire grammar has no modules; surface-only shape | Accept, `S3B_QUALIFIED_INFER_OK`; no negative |
| P1-8 | Capture-avoiding substitution: method's own parameter vs caller's | `s3b_method_capture.sio` (plus `s3b_method_own_param.sio`) | Apply is specified capture-free (§7); `G0_first`/`G0_second`/`G0_swap` exercise substitution, but no dedicated capture-trap witness found by name | Accept, `S3B_METHOD_CAPTURE_OK`; existing negative `s3b_method_capture_broken.sio` is E008 (return type), not a bound/E315 test |
| P1-9 | Parameter fixed only by the result (phantom) | `s3b_phantom.sio` (`make<T>() -> Marker<T>`) | Closest: `G0_later_argument` (evidence checked for a parameter Var never forwards); §7 rigid parameters are “never inferred from a use” | Accept, `S3B_PHANTOM_OK`; no non-inferrable negative |

Out of P1 scope (later slices, already covered by the Mac map):
`s3b_assoc_*`, `s3b_pair_*` (slice 2) and `s3b_fnarg_*` (slice 3, negative
is E009). Gap summary, now sharper: on the SC side the bound-refusal shape
is well covered (P1-5 row), so the remaining holes are the **surface**
shapes with no SC counterpart (P1-6 borrows, P1-7 qualification) and the
two shapes whose trap is not yet witnessed on either side (P1-8 capture
hiding a bound, P1-9 unsolved phantom). A surface elaborator that drops
the bound obligation in exactly those four shapes would agree with both
positive corpora and still diverge from the lint on the elaborated SC.

## 2. Proposed negatives (pre-E13: proposals, not fixtures)

Each proposal is a minimal delta from its positive control, so a failure
localises to one mechanism. Sketches are surface Sounio for the future
fixture; the SC witness is the elaborated form the lint re-checks.

### N1 — Name capture hides a bound (from P1-8)

- Proposed name: `s3b_method_capture_bound_broken.sio` (not created).
- Delta from `s3b_method_capture.sio`: add `trait Shape`, bound the
  method's own parameter (`fn keep<U: Shape>(...)`), keep the call
  `s.keep::<i64>(7)` inside `fn user<U: Shape>(s: S<U>)`, and provide **no**
  `impl Shape for i64`.
- Expected obligation: `Obl(S::keep, U_method, i64, Shape, user call-site, this module)`
  — unsatisfied, refuse **E315**.
- Discriminates: if substitution captures the method's `U` with the
  caller's bounded `U: Shape`, the obligation reads as discharged by the
  caller's bound and the program is wrongly accepted (the existing E008
  control cannot see this). Lint must refuse the explicit application
  `keep @i64` after capture-avoiding renaming (`U_method ≠ U_caller`).

### N2 — Borrowed bound violated (from P1-6)

- Proposed name: `s3b_borrowed_bound_broken.sio` (not created).
- Delta from `s3b_borrowed_bound.sio`: keep `borrowed<T: Shape>(x: &T)`
  and `borrowed_mut<T: Shape>(x: &!T)`, add an unused generic caller that
  instantiates through a borrow, e.g. `borrowed::<i64>(&7)`, with no
  `impl Shape for i64` (one call per file variant, `&` first; `&!` as its
  twin if E13 wants both).
- Expected obligation: `Obl(borrowed, T, i64, Shape, call-site, this module)`
  on the **pointee** type after stripping `&`/`&!` — unsatisfied, **E315**.
- Discriminates: an elaborator that checks bounds only on ground argument
  types and skips the obligation behind a `TyParam`-pointee borrow (the
  round-4 shape of PR #3792) accepts; lint on `borrowed @i64` must refuse.

### N3 — Qualified callee loses its bound (from P1-7)

- Proposed names: `s3b_qual_bound_helper.sio` / `s3b_qual_bound_mid.sio` /
  `s3b_qual_bound_main.sio` (not created), mirroring the positive trio.
- Delta from `s3b_qual_*`: helper declares
  `pub fn needs<T: Shape>(x: T) -> i64` (trait in helper, no `Shape for i64`
  anywhere); mid keeps the unused generic body
  `pub fn g<U>(u: U) -> i64 { s3b_qual_bound_helper::needs(7) }` with no
  turbofish, so `T := i64` is inferred from the literal at a **qualified**
  callee in another module.
- Expected obligation: `Obl(s3b_qual_bound_helper::needs, T, i64, Shape, g call-site, s3b_qual_bound_helper)`
  — the defining module comes from the item itself (decision 7, no global
  module cursor), unsatisfied, **E315**.
- Discriminates: the historical `SPEC_CURRENT_MODULE_ID` defect class —
  resolving the callee (and its bounds) in the caller's module loses the
  bound and accepts. Positive control `s3b_qual_main` must stay accepted,
  so qualification itself is not the refusal reason.

### N4 — Non-inferrable argument leaves the obligation unsolved (from P1-9/P1-2)

- Proposed name: `s3b_phantom_bound_broken.sio` (not created).
- Delta from `s3b_phantom.sio`: bound the return-only parameter,
  `fn make<T: Shape>() -> Marker<T>`, and call it where nothing fixes `T`:
  no turbofish, no argument, result bound to a wildcard/discarded in an
  unused generic body. `T` occurs only in the result type and the bound.
- Expected obligation: `Obl(make, T, ?T, Shape, call-site, this module)`
  with `?T` still unsolved at the end of elaboration — the obligation
  **cannot be discharged**, so the program is refused and no explicit type
  application with a free metavariable may reach the lint as “satisfied”.
- Code caveat (decision needed at E13, not assumed here): today's E315
  fires when a concrete argument lacks the impl; an unsolved `?T` is a
  distinct failure (undischarged obligation vs violated obligation).
  Proposal: predict refusal, record the candidate code as
  **E315-undischarged**, and let the t560/founder ruling either extend
  E315 or assign a separate inference code. The coincidence test is
  unaffected: elaborator refuses ⇔ lint never receives a dangling-`?T`
  application. Positive controls `s3b_phantom` (unbounded) and P1-4 must
  stay accepted.

## 3. Conference protocol

Mac: predictions above are recorded before any run. Local
`./bin/souc check` returns `verdict=UNKNOWN` from the Linux-x86_64
prebuilt on Darwin arm64 and is never a verdict (Mac map §1). Lane P3
(OCaml twin) does run here and was measured 2026-12-25 at 97/97 agreement
on `tests/sc_generic/` (bytecode; native link broken on this host, Mac
map §2), so an SC-side rendering of N1/N4 can be conferenced on this Mac;
N2/N3 have no wire-grammar rendering (borrows, modules) and stay
surface-only.

t560 (authoritative, for E13 when opened): create the four fixtures, add
`refused`-style rows to `scripts/ci/generic_body_check_gate.sh` patterning
`^error\[E315\]` at the named call site (N4 per the code ruling), keep all
nine positive/existing rows green, and record elaborator-vs-lint E315 set
equality per witness. The lint lanes exist for SC (`SCCore.Generic`,
`tools/sc_lint_ml/`), so layer (a) can now be claimed against the lint on
the elaborated SC, not only against today's checker+specializer pair —
provided the elaborated SC of each fixture is actually produced and fed
to a lane, which is E13's wiring to build.
