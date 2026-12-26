<!-- docs:meta
topic_id: repo.docs.compiler.sc-generic-p1-negatives-proposal
authority: repo_only
audience: contributors
last_validated: 2026-12-26
validated_by: muse (Mac lane P3 audit + measured Linux x86_64 surface runs via Lima souc-linux)
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-generic-p1-negatives-proposal
-->

# SC generic P1 — mapping of the 9 witnesses and proposed negatives (pre-E13)

Scope: corpus mapping, proposals, and **scratch measurements** of prototype
surface programs (2026-12-26). The generic SC grammar and its Lean extension
(E11/E12, owned by t560) have landed ([SC grammar](SC_GRAMMAR_AND_TYPING.md) §7,
`SCCore.Generic`, `tests/sc_generic/`); this file does **not** redefine them,
does **not** start E13, and creates no `.sio` fixture and no gate wiring in
the repository. Proposed file names below are names for a future E13 to
create, not files in this tree. Prototype programs and candidate patches in
§2 were written and run only in guest `/tmp` or scratch guest source copies
inside the Lima VM `souc-linux` — never committed to `self-hosted/` or
`tests/`. Authority:
[ADR-033](../decisions/adr-033-sc-elaboration-and-specialization.md)
decisions 8–10 and §“Grammar and Lean extension”, plus the Mac map in
[SC_GENERIC_P1_MAC_WITNESS_MAP.md](SC_GENERIC_P1_MAC_WITNESS_MAP.md).

E315 as implemented today (OBSERVED; line refs re-verified on current
50,795-line `check.sio` at `e1830fdee0`): a type argument that does not
implement a trait bound of the callee's type parameter is refused at the
call site, once per unsatisfied bound, with arguments matched to
parameters **by name** in the check lane
(`checker_check_instantiation_bounds_inplace`, `self-hosted/check/check.sio:9191`)
and by template parameter order in the specializer
(`spec_check_instance_bounds`, `self-hosted/check/specializer.sio:2136`,
message at 2160). A caller's own type parameter satisfies the bound only
when it declares the same bound (`checker_tb_arg_satisfies_inplace`,
`check.sio:9160` — note `is_error_or_unknown(arg)` returns `true` at 9161,
and caller type params are looked up **by name** via `tb_lookup_type_param`,
`check.sio:1293`, against `tb_cur_fn_type_params()`).
`docs/llm-guide/error-catalog.md` E315. ADR-033 requires the future lint to
re-check exactly these obligations on every explicit type application in
elaborated SC, so each negative below names its obligation as
`Obl(callee, param, arg, trait, call-site, defining-module)`. Coincidence
criterion for every row: elaborator E315 set = lint E315 set on the
elaborated SC (agreement layer (a)), and the positive control still passes
layers (a)–(c).

Surface measurement setup (2026-12-26, Lima `souc-linux`, Alpine x86_64 under
qemu, `SOUNIO_CHECK_GENERIC_BODIES=1`, both `souc check` and `souc compile`
run per prototype). Verdicts/codes below agreed on **every** baseline binary
tested: the pre-2026-12-25 prebuilt (Dec-07 refresh, `c2990e5922`), the current
Dec-25 prebuilt (`bin/madaros-linux-x86_64.gz` at `e1830fdee0`, ELF sha256
`d8654a20…` matching `madaros.gate-receipt`), and a Madaros compiled from
`self-hosted/` at `fa4c01b85e`. A Madaros compiled from the verified **current** `self-hosted/`
source (`check.sio` 50,795 lines, sha256 `262a3170…37606` at `e1830fdee0`/
`65c413b923`) produced the **same** baseline verdicts on every row and the
same before/after patch outcomes (see N4 table below and Mac map §1.1 rows
5–6 for build provenance).

## 1. The 9 P1 witnesses mapped to `tests/generic_body_check/s3b_*`

The canonical P1 witness list is now `tests/sc_generic/` (G0/G1 ids,
landed with the §7 grammar); `P1-1…P1-9` below remain local **surface**
labels by construct, with the closest canonical SC counterpart named per
row (file names observed 2026-12-25). Gate expectations were verified by
running the full gate in Lima on 2026-12-26 (Mac map §1.1).

| P1 label | Grammar construct (decision 9.1) | Surface counterpart | SC counterpart (`tests/sc_generic/`) | Verdict today (gate-verified in Lima) |
|---|---|---|---|---|
| P1-1 | Item-level type abstraction + explicit type application (turbofish) | `s3b_infer_main.sio` (`identity::<i64>(1)`) / `s3b_infer_mod.sio` | `G0_forward_*` family (Abstract/Apply) | Accept, `W5_INFERRED_CALL_OK` |
| P1-2 | Implicit argument solved as metavariable, explicit in SC | `s3b_infer_main.sio` (`identity(7)`, inferred from literal) | None — §7 solves metavariables upstream (decision 3); SC sees only explicit application | Accept (same run) |
| P1-3 | Nested type application `Outer<T>[Inner<T>]` | `s3b_nested_main.sio` / `s3b_nested_mod.sio` | `G0_nested` | Accept, `W4_NESTED_GENERIC_FIELD_OK` |
| P1-4 | Bound obligation discharged | `s3b_bound_valid.sio` (`needs(7)`, `Shape for i64` present) | `G0_bound_ok` | Accept, `GBC_BOUND_VALID_RAN` |
| P1-5 | Bound obligation refused | `s3b_bound_broken.sio` (same call, no impl) | `G0_bound_absent` (also `G0_bound_pair`, `G0_missing`, `G0_later_argument`, `G0_rigid_evidence`) | Refuse E315 at `s3b_bound_broken::user` — the only E315 negative in `tests/generic_body_check/` (outside it, `tests/compile-fail/trait_bound_unsatisfied_e315.sio` is also a free function, `sigma_of::<SrNa>`) |
| P1-6 | Bound through borrowed parameter `&T` / `&!T` | `s3b_borrowed_bound.sio` (`x.area()` on `&T`, `&!T`) | None — the wire grammar has no borrows; surface-only shape | Accept, `S3B_BORROWED_BOUND_OK`; no negative |
| P1-7 | Type application at a qualified callee, module carried by the item (decision 7) | `s3b_qual_main.sio` / `s3b_qual_mid.sio` (`s3b_qual_helper::identity(7)`) / `s3b_qual_helper.sio` | None — the wire grammar has no modules; surface-only shape | Accept, `S3B_QUALIFIED_INFER_OK`; no negative |
| P1-8 | Capture-avoiding substitution: method's own parameter vs caller's | `s3b_method_capture.sio` (plus `s3b_method_own_param.sio`) | Apply is specified capture-free (§7); `G0_first`/`G0_second`/`G0_swap` exercise substitution, but no dedicated capture-trap witness found by name | Accept, `S3B_METHOD_CAPTURE_OK`; existing negative `s3b_method_capture_broken.sio` is E008 (return type), not a bound/E315 test |
| P1-9 | Parameter fixed only by the result (phantom) | `s3b_phantom.sio` (`make<T>() -> Marker<T>`) | Closest: `G0_later_argument` (evidence checked for a parameter Var never forwards); §7 rigid parameters are “never inferred from a use” | Accept, `S3B_PHANTOM_OK`; no non-inferrable negative (see N4: unsolved bounded phantom is also not refused on the surface today) |

Out of P1 scope (later slices, already covered by the Mac map):
`s3b_assoc_*`, `s3b_pair_*` (slice 2) and `s3b_fnarg_*` (slice 3, negative
is E009). Gap summary: on the SC side the bound-refusal shape is well covered
(P1-5 row). On the surface side, N1 and N3 are ready-to-wire negatives today
with corrected rationales; N2 is wireable only in its unused-generic-body
form (and with its mechanism stated accurately); and N4 turns out to be a
**live surface acceptance hole**, not a fixture that can be added to
`refused` today.

## 2. Proposed negatives — with measured prototype results (2026-12-26)

Each proposal is a minimal delta from its positive control. Summary of what
we measured when running the prototypes on Linux x86_64 via Lima (`check`
and `compile` agreed in `rc` and code on every row):

| Proposal | Measured result today | Ready for E13 as `refused` today? |
|---|---|---|
| **N1** sketch (`keep<U: Shape>`, `s.keep::<i64>(7)` inside `user<U: Shape>`, no `impl Shape for i64`) | Refused **E315** (`rc=1`), `error[E315] in <mod>::user at ...` | **Yes**, with corrected rationale (method-turbofish E315, not capture-hiding) |
| **N2** sketch `borrowed::<i64>(&7)` placed in `main` | Refused **E315** (`rc=1`), but **specializer message format with no `::fn` suffix**: ``error[E315]: type argument `i64` does not implement trait `Shape`, a bound of type parameter `T` of `borrowed` `` | Only with pattern `^error\[E315\]` (no `::name`) — prefer next row |
| **N2** call placed in unused generic body `fn user<U>(u: U) -> i64 { borrowed::<i64>(&7) }` | Refused **E315** (`rc=1`), `error[E315] in <mod>::user at ...` | **Yes**, recommended form; pattern `^error\[E315\].*s3b_borrowed_bound_broken::user ` |
| **N3** trio (`s3b_qual_bound_*`, `s3b_qual_bound_helper::needs(7)` inside `mid::g<U>`) | Refused **E315** (`rc=1`), `error[E315] in s3b_qual_bound_mid::g at ...` | **Yes**, as sketched (exact prototype below) |
| **N4** sketch (`make<T: Shape>() -> Marker<T>` called `let m = make()` with no turbofish) | **Accepted** (`rc=0`, no diagnostics), **compiled and ran** (sentinel printed) — in unused generic body AND in `main`, on every prebuilt and source-built binary tested | **No** — current compiler drops the obligation; needs ruling + fix (candidate patch tested below) |

### N1 — Method-turbofish bound refusal (from P1-8); capture rationale corrected

- Proposed name: `s3b_method_capture_bound_broken.sio` (not created).
- Tested sketch:

  ```sio
  trait Shape { fn area(self) -> i64 }
  struct S<T> { x: T }
  impl S<T> {
      fn keep<U: Shape>(self: &S<T>, ignored: U) -> T { self.x }
  }
  fn user<U: Shape>(s: S<U>) -> U {
      s.keep::<i64>(7)
  }
  fn main() -> i32 with IO { println("N1_RAN") 0 }
  ```

- Expected SC obligation: `Obl(S::keep, U_method, i64, Shape, user call-site, this module)`
  — unsatisfied, refuse **E315**. Measured surface result matches: E315 at
  `user` in both `check` and `compile` (`rc=1`).
- **Correction to the earlier "Discriminates" paragraph:** the claim that
  name capture makes `i64`'s obligation read as discharged by the caller's
  `U: Shape` does not hold for this call in today's check lane. In the
  turbofish branch, `checker_check_instantiation_bounds_inplace` is called
  with `lowered_type_args` (`[i64]` from `::<i64>`) directly
  (`check.sio:18610–18612`), independent of receiver substitution and of
  whether binder `U` captures `U_caller` in `effective_params`. Signature
  capture of `U_caller` under method binder `U` affects substituted types
  such as `T` — which is what `s3b_method_capture_broken.sio` already
  catches as **E008**. Measured variant without turbofish (`s.keep(x)` with
  `x: U`, caller `U: Shape` or unbounded): refused with **E009** (`argument
  type does not match parameter`), not E315 — non-turbofish inference here
  (`s3b_infer_scalar_args_inplace`, `check.sio:50668`) infers only from
  scalar literals.
- **Real value of N1 for E13:** it is a clean negative for **method calls
  with explicit type application** violating a trait bound. Existing E315
  negatives are free functions (`s3b_bound_broken` without turbofish;
  `trait_bound_unsatisfied_e315.sio` with free-function turbofish). On the
  SC side, `keep @i64` elaborated from the method application must carry
  the `Shape` obligation and be refused by the lint even though the free-fn
  and method paths elaborate through different call forms. Suggested gate
  row: `refused 1 $T/s3b_method_capture_bound_broken.sio '^error\[E315\].*s3b_method_capture_bound_broken::user '`.

### N2 — Borrowed bound refusal (from P1-6); scope/format finding and pointee correction

- Proposed name: `s3b_borrowed_bound_broken.sio` (not created).
- Measured facts:
  - `&7` (reference to an integer literal rvalue) is accepted by the
    compiler — syntax is not the failure point.
  - `borrowed::<i64>(&7)` is refused with E315 in **both** `check` and
    `compile`, **but the diagnostic format depends on the enclosing scope**:
    - In `main` (concrete/specialized code): specializer format
      ``error[E315]: type argument `i64` ...`` with **no** `::fn` location
      suffix (in both `check` and `compile`). A gate pattern like
      `^error\[E315\].*::main` fails on that output.
    - In an unused generic body `fn user<U>(u: U) -> i64 { borrowed::<i64>(&7) }`:
      check-lane format `error[E315] in <module>::user at ...`, with
      `::user` present, in both `check` and `compile`.
  - Recommended E13 fixture: keep `trait Shape`, `borrowed<T: Shape>(x: &T)`
    and `borrowed_mut<T: Shape>(x: &!T)` as in `s3b_borrowed_bound.sio`, add
    the unused generic caller `fn user<U>(u: U) -> i64 { borrowed::<i64>(&7) }`
    (one call per file; `&!` as a separate variant if E13 wants both).
    Suggested gate row: `refused 1 $T/s3b_borrowed_bound_broken.sio '^error\[E315\].*s3b_borrowed_bound_broken::user '`.
- Expected SC obligation: `Obl(borrowed, T, i64, Shape, call-site, this module)`
  with `arg = i64` — `T` binds directly to the pointee type (`borrowed<T>(x: &T)`
  takes `&T`), so no `&`/`&!` stripping is applied to an explicit type argument
  `i64`. **Correction to the earlier mechanism claim:** N2 does **not**
  exercise an E315 check on a `TyParam` pointee — explicit turbofish `::<i64>`
  already substitutes `T := i64` (ground pointee) before the E315 call. It
  tests concrete-turbofish bound enforcement behind a reference formal.
  Measured neighboring non-turbofish shapes:
  - `borrowed(x)` without turbofish inside `fn user<U>(x: &U)` (`U`
    unbounded) refuses **E009** (`argument type does not match parameter`).
  - `x.area()` on `x: &T` inside `fn bad<T>(x: &T)` (`T` unbounded) refuses
    **E316** (`no trait bound of this type parameter declares the method`),
    from `checker_check_bounded_type_param_method_call_inplace`
    (`check.sio:9225`).
  So the `TyParam`-pointee skip risk (round-4 shape of PR #3792) is not what
  this surface fixture discriminates via E315. On the SC side borrows have no
  wire-grammar form (§1), so N2 remains a surface-only guard while a direct
  SC-side borrow witness would require grammar/wire support beyond P1.
  Positive control `s3b_borrowed_bound` must stay accepted.

### N3 — Qualified callee bound (from P1-7) — verified as sketched

- Proposed names: `s3b_qual_bound_helper.sio` / `s3b_qual_bound_mid.sio` /
  `s3b_qual_bound_main.sio` (not created).
- Exact prototype measured (all three files in one scratch directory):

  ```sio
  // s3b_qual_bound_helper.sio
  module s3b_qual_bound_helper
  pub trait Shape { fn area(self) -> i64 }
  pub fn needs<T: Shape>(x: T) -> i64 { 1 }
  ```
  ```sio
  // s3b_qual_bound_mid.sio
  module s3b_qual_bound_mid
  use s3b_qual_bound_helper
  pub fn g<U>(u: U) -> i64 { s3b_qual_bound_helper::needs(7) }
  pub fn h() -> i64 { 0 }
  ```
  ```sio
  // s3b_qual_bound_main.sio
  use s3b_qual_bound_mid::{h}
  fn main() -> i32 with IO { let _ = h() println("Q_RAN") 0 }
  ```

  (For the committed fixture, mirror `s3b_qual_main.sio`'s header/run style
  for consistency — the refusal fires at compile/check time regardless.)
- Measured result: `error[E315] in s3b_qual_bound_mid::g at ...` (`rc=1`) in
  **both** `check` and `compile`. Even though `main` imports only `h` and
  `g` is an unused generic body, `g`'s call to the cross-module qualified
  `needs` is bound-checked. Note `needs(7)` has no turbofish: `T := i64` is
  inferred from the literal at a qualified callee in another module, and
  the trait `Shape` is looked up from the callee's own defining module.
- Expected SC obligation: `Obl(s3b_qual_bound_helper::needs, T, i64, Shape, g call-site, s3b_qual_bound_helper)`
  — defining module from the item itself (decision 7, no global module
  cursor), unsatisfied, **E315**. Discriminates the historical
  `SPEC_CURRENT_MODULE_ID` defect class (resolving callee/bounds in the
  caller's module loses the bound and accepts). Positive control
  `s3b_qual_main` must stay accepted. Suggested gate row:
  `refused 1 $T/s3b_qual_bound_main.sio '^error\[E315\].*s3b_qual_bound_mid::g '`
  (pattern `::g`, the generic body where the obligation is checked — not
  `::main`). Modules have no wire-grammar rendering (§1), so SC-side
  agreement applies to the elaborated SC once E13's elaborator produces it.

### N4 — Undischarged `?T` on a return-only bounded parameter (from P1-9/P1-2): LIVE SURFACE HOLE + tested candidate patch

- Proposed name (future): `s3b_phantom_bound_broken.sio` (not created).
- Tested prototype:

  ```sio
  trait Shape { fn area(self) -> i64 }
  struct Marker<T> { tag: i64 }
  fn make<T: Shape>() -> Marker<T> { Marker { tag: 0 } }
  fn user<U>(u: U) -> i64 { let m = make() m.tag }
  fn main() -> i32 with IO { println("N4UG_RAN") 0 }
  ```

  (Also tested: `let m = make()` directly in `main` with `m.tag` used, and
  a two-bounded-param version `make<T: Shape, V: Shape>() -> Marker<T, V>`.)
- Expected SC obligation: `Obl(make, T, ?T, Shape, call-site, this module)`
  with `?T` unsolved — §7 rigid SC parameters are never inferred from a use
  and elaboration must produce an explicit application or refuse; no
  explicit application with a dangling metavariable may reach the lint as
  “satisfied”.
- **Measured surface actual behavior today:** all three no-turbofish N4
  variants were **accepted** by both `souc check` and `souc compile`
  (`rc=0`, zero diagnostics) and the resulting ELF **ran with `rc=0`** and
  printed its sentinel (`N4UG_RAN`, `N4M_RAN`, `N4TP_RAN`) — inside an
  unused generic body AND in `main`. This reproduced identically on the
  Dec-07 prebuilt, the current Dec-25 prebuilt (`d8654a20…`), and a Madaros
  built from `fa4c01b85e` source. With explicit turbofish `make::<i64>()`
  and no impl (`n4_turbofish`), E315 fires normally (`rc=1`).
- **Root cause (localised on current `check.sio`):** in
  `checker_check_call_direct_sig_generics_inplace` (`check.sio:18585`), the
  no-turbofish `None` arm (lines 18615–18638) calls
  `s3b_infer_scalar_args_inplace` (`check.sio:50668`), which returns `Some`
  only when every one of up to 4 generic parameters is pinned by a scalar
  literal argument (`if !f0 || ... { return None }`). For `make()` (zero
  arguments) or non-literal-only arguments it returns `None`, and
  `None => {}` at line **18635** skips
  `checker_check_instantiation_bounds_inplace` (`check.sio:9191`) entirely.
  The specializer likewise emits a runnable ELF for the `main` case
  (`Marker`'s field `tag: i64` has layout independent of `T`).
- **E13 gate consequence:** N4 **cannot** be added as a `refused` row today —
  the program is accepted, so that gate row would fail immediately.
- **Maintainer decision needed (per AGENTS.md §6 exception 1 — language
  semantics choice; reason no compiler edit is committed here):**
  1. Error code for undischarged `?T`: extend **E315** (as in the candidate
     patch below) or assign a distinct inference/undischarged-obligation
     code (`E315-undischarged` remains a placeholder label, not a real
     compiler code). The coincidence criterion itself is unaffected:
     elaborator refuses ⇔ lint never receives a dangling-`?T` application.
  2. Bare-name semantics when the enclosing function has a same-named
     bounded parameter (see caveat below). Note the forwarding shape
     `fn caller<T: Shape>() -> Marker<T> { make() }` already refuses with
     **E008** today in both baseline and patched compilers.
- **Candidate patch tested on Madaros (prototype in guest scratch copy
  only — NOT committed to `self-hosted/`):** one line-body change in the
  `None` arm of `checker_check_call_direct_sig_generics_inplace`, reusing
  the existing `s3b_bare_param_args` helper (`check.sio:50740`, builds the
  `TypeEntryList` of bare names in `gnames` order):

  Applies cleanly with `git apply` on current `check.sio` (at `fa4c01b85e`
  the same hunk is at line 18034):

  ```diff
  diff --git a/self-hosted/check/check.sio b/self-hosted/check/check.sio
  --- a/self-hosted/check/check.sio
  +++ b/self-hosted/check/check.sio
  @@ -18632,7 +18632,9 @@
                               checker_check_instantiation_bounds_inplace(c, e.span, direct_sig.type_params, gnames, inferred_args)
                           }
                       }
  -                    None => {}
  +                    None => {
  +                        checker_check_instantiation_bounds_inplace(c, e.span, direct_sig.type_params, gnames, s3b_bare_param_args(gnames))
  +                    }
                   }
               }
           }
  ```

  Why bare names: an unbounded parameter has empty `bounds`, so
  `checker_check_instantiation_bounds_inplace` skips it and unbounded code
  is untouched. A bounded parameter left as bare `T` fails
  `tb_type_implements` and, if the enclosing function does not declare a
  same-named parameter carrying that trait, fails
  `checker_tb_arg_satisfies_inplace` → E315.

  Measured before/after on Madaros built from `fa4c01b85e` source (ELF built
  from unmodified `fa4c01b85e` `self-hosted/` vs same tree + the 3-line diff
  above, in guest scratch copies):

  | Program | Baseline (before patch) | Candidate patch (after) |
  |---|---|---|
  | `n4_unused_generic` (`make()` in `user<U>`) | `rc=0` check+compile, runs `N4UG_RAN` | **E315** `in ...::user` (`rc=1` check+compile) |
  | `n4_in_main` (`make()` in `main`, `m.tag` used) | `rc=0` check+compile, runs `N4M_RAN` | **E315** `in ...::main` (`rc=1` check+compile; check lane catches before specialization so `::main` is in the message) |
  | `n4_two_params` (`make<T: Shape, V: Shape>()`) | `rc=0` check+compile, runs `N4TP_RAN` | **2 × E315** (one per unsatisfied bound) `in ...::user` (`rc=1` check+compile) |
  | `pos_turbofish_impl` (`make::<i64>()` WITH `impl Shape for i64`) | Accept + run | Accept + run (`POS_TURBO_RAN`, unchanged) |
  | `pos_unbounded_bare` (unbounded `make_u<T>()` called `make_u()` no turbofish) | Accept + run | Accept + run (`POS_UNBOUNDED_RAN`, unchanged) |
  | `s3b_phantom.sio` (unbounded phantom control) | Accept + run | Accept + run (`S3B_PHANTOM_OK`, unchanged) |
  | `n1_sketch`, `n2` (both scopes), N3, `s3b_bound_broken` | E315 | E315 (unchanged) |
  | `n4_forward_same_name` (`caller<T: Shape>` calling `make()`) | E008 (`caller`) | E008 (`caller`) (unchanged; patch does not alter unification) |

  Official `generic_body_check_gate.sh` on that `fa4c01b85e` patched Madaros:
  **`GENERIC_BODY_CHECK_GATE_OK`** (355.7 s wall). Results on the verified
  current-source (50,795-line `check.sio`, sha256 `262a3170…37606`) builds:
  **reproduced 1:1** — baseline (`madarosCur-base.elf`) accepted and ran all
  three no-turbofish N4 variants (`rc=0`) while patched
  (`madarosCur-fix.elf`) refused all three with E315 (`::user` for
  `n4_unused_generic`, 2 × E315 `in ...::user` for `n4_two_params`, and
  E315 `in ...::main` for `n4_in_main`, `rc=1` in `check` and `compile`),
  with every positive control and N1/N2/N3 row unchanged. Official
  `generic_body_check_gate.sh` returned **`GENERIC_BODY_CHECK_GATE_OK`**
  (rc=0) on **both** current-source ELFs (95 s wall each, run concurrently
  from the guest-local verified copy).

  Remaining caveats before landing this in `self-hosted/`:
  - Code choice and bare-name semantics need the t560/founder ruling above.
  - Bare-name fallback is name-based: `tb_lookup_type_param` searches
    `tb_cur_fn_type_params()` by name, so an enclosing param with the same
    name and matching bound can discharge the bare-name obligation even if
    conceptually distinct.
  - Blast radius beyond `generic_body_check_gate.sh` and the targeted
    controls was **not** swept: bounded generic functions called without
    turbofish and with only non-literal arguments elsewhere in stdlib,
    examples and tests could newly refuse and need a full-corpus run on
    native-speed Linux before merging.

## 3. Conference and gate protocol

Mac: native Darwin `./bin/souc check` returns `verdict=UNKNOWN` from the
Linux-x86_64 prebuilt on Darwin arm64 and is never a verdict. On this Mac:
- Lane P3 (OCaml twin) runs natively and was measured 2026-12-25 at 97/97
  agreement on `tests/sc_generic/` (bytecode; native link broken on this
  host, Mac map §2); Lean `sc-core-check` also runs natively (97/97). An
  SC-side rendering of N1/N4 can therefore be conferenced natively on this
  Mac. N2/N3 have no wire-grammar rendering (borrows, modules) and stay
  surface-only until elaborated.
- Surface `.sio` verdicts for today's checker/specializer lanes run on this
  Mac inside the Lima VM `souc-linux` (Mac map §1.1), on prebuilt or fresh
  source-built Madaros.

t560 (authoritative for E13 when opened):
1. Create **N1**, **N2 (unused-generic-body form)** and **N3** fixtures and
   add the three `refused` gate rows given in §2 (patterns
   `^error\[E315\].*s3b_method_capture_bound_broken::user `,
   `^error\[E315\].*s3b_borrowed_bound_broken::user ` and
   `^error\[E315\].*s3b_qual_bound_mid::g ` — all three diagnostic formats
   verified on Linux x86_64 in both `check` and `compile`). Keep all
   existing gate rows green.
2. **N4:** do **not** wire as `refused` until the code/semantics ruling and a
   compiler fix land. The 3-line candidate above is measured to close N4
   (E315 with one diagnostic per unsatisfied bound, `check` and `compile`
   agreeing) while keeping all positive controls and
   `generic_body_check_gate.sh` green. Before landing, run the full native
   test corpus on Linux/t560 to catch non-literal-inference bounded callers
   elsewhere in the repo.
3. Layer (a) can now be claimed against the lint on the elaborated SC
   (`SCCore.Generic`, `tools/sc_lint_ml/` plus Lean `sc-core-check`),
   provided the elaborated SC of each fixture is actually produced and fed
   to a lane — E13's wiring to build. Until that elaborator wiring exists,
   §2's surface rows are measured against today's checker+specializer pair.
