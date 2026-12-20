<!-- docs:meta
topic_id: repo.docs.compiler.sc-core-lint-e13
authority: repo_only
audience: contributors
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.sc-core-lint-e13
-->

# OCaml twin + three-way agreement (E13) — L2/E13, ADR-033 decision 9

Status: **Done on the P1 corpus.** Imports E11 (`muse/l2-sc-generic-p1`:
`formal/SCCore.lean` §13–14, `SC_GENERIC_SHAPE_P1.md` §8, corpus with
N1..N4) and E12 (`muse/l2-e12-core-lint`: `sc_core_lint.sio`, 27
assertions, `COINCIDENCE_P1_OK`) verbatim; neither Lean nor the lint is
rewritten. The only imported-file edit is `coincidence_p1.sh`, whose
refusal set predated N1..N4.

## Twin

`tools/sc_core_lint_ocaml/` (`sc_lint.ml`, dune): same obligation codes
1–12, same 3-state form abstraction, same `holeTy`/`reqOK`/`gcall`
rules and impl/bound table as the Sounio lint. Source sets are int
lists + `Unknown` (lint: masks). Full `LinF` coefficients were not
needed: no corpus verdict turns on proved cancellation of two live
forms, the one place the 3-state abstraction is conservative.

## Corpus and coverage

`tests/sc_twin_e13/corpus.tsv`: the 13 surface witnesses hand-elaborated
to SC (`corpus.ml` mirrors `scl_test_p1_coincidence` for the 9 P1 cases
and adds N1..N4; `formal/SCCoreE13Eval.lean` re-encodes the covered
rows for Lean `typeOf`, alpha names T=1/U=2 becoming positions 0/1).

Lean `typeOf` has no impl table — `GBound` carries only the contract —
so the 6 verdicts that turn on bound discharge (`P1-BOUND-VALID`,
`P1-BOUND-REFUSED`, N1..N4, all `OBL-BOUND`/E315) are `uncovered` on
the Lean side and are never counted as agreement. The other 7 turn
only on arity, `gcall` body typing and the `mcall` hole rule.

## Result (2026-12-20, t560)

`sh tests/sc_twin_e13/three_way_p1.sh` → `THREE_WAY_P1_OK`:
surface+OCaml 13/13 (8 accept, 5 refuse `OBL-BOUND` naming
`(Shape, T)` resp. `(Shape, U)` for N2), Sounio lint 27 assertions OK,
Lean covered 7/7, uncovered 6. OCaml unit mirror of the lint's 18
non-corpus assertions: 18/18. Wired to CI in the L2 consolidation: the Lean Proofs job runs
`three_way_p1.sh` (ocamlc fallback when dune is absent) and
`classify_ci_impact.sh` marks the twin/corpus/lint paths `lean`. Next:
if a future corpus case needs proved cancellation, lift both twins to
full `LinF` together.
