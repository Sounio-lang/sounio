New tool `tools/sc_lint_ml/`, an independent OCaml (standard library only)
implementation of Core Lint for generic Sounio Core, written from
`docs/compiler/SC_GRAMMAR_AND_TYPING.md` sections 2-4 and 7 and the witness
corpus. It reads one `tests/sc_generic/*.scg` file and prints the canonical
`typed <TYPE>` or `refused <CODE>` line. `scripts/ci/sc_lint_ml.sh` builds it
with dune and compares it with every `.expect`. It is the third of the three
implementations whose agreement ADR-033 decision 9 takes as the receipt.

It implements the coordinator rulings of 2026-12-20: inverted Knight bounds are
refused with E314 (R1), and coefficients are exact integers (`zint.ml`, R2).
A natural that the tool cannot represent stops it with exit status 2 and no
verdict.
