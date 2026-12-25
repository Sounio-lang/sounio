# sc_twin_e13 — three-way agreement harness (L2/E13)

Design: [`SC_CORE_LINT_E13.md`](../../docs/compiler/SC_CORE_LINT_E13.md).
Twin: [`tools/sc_core_lint_ocaml/`](../../tools/sc_core_lint_ocaml/).
Corpus table: `corpus.tsv` (13 witnesses; `lean=uncovered` rows are
never counted as agreement).

Run: `sh tests/sc_twin_e13/three_way_p1.sh` → `THREE_WAY_P1_OK` with
`AGREEMENT surface+ocaml=13/13 lean_covered=7/7 uncovered=6`.
Needs `dune` or `ocamlc`, plus `lake` (elan), on PATH. Wired to CI:
Lean Proofs job in `.github/workflows/ci.yml`.
