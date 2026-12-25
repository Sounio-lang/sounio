# sc_lint_ml: independent OCaml twin of Core Lint for generic SC

Lane P3 of generic Sounio Core (ADR-033 decision 9). One of three
implementations of Core Lint whose agreement on `tests/sc_generic/` is the
receipt.

**Independence.** Written from `docs/compiler/SC_GRAMMAR_AND_TYPING.md`
(sections 2-4 and 7, including the wire grammar) and the `*.scg` / `*.expect`
corpus only. The author did not read `formal/SCCore.lean` beyond what the spec
quotes, nor `tests/sc_generic/DERIVATIONS.md`, nor the P2 and P4 lanes.

**Dependencies.** OCaml (tested with 4.14.2) and dune (tested with 3.24.2).
Standard library only; no opam packages. Coefficients are exact integers
(`zint.ml`, ruling R2 of 2026-12-20): there is no wraparound and no silent
release. A natural (name, key, node, site) that a native int cannot hold is a
resource refusal: exit 2 and no verdict.

```bash
scripts/ci/sc_lint_ml.sh                      # build, selftests, run the corpus, count
dune build --root tools/sc_lint_ml            # build only
_build/default/sc_lint_ml.exe FILE.scg        # one witness
```

Output is exactly one line, `typed <TYPE>` or `refused <CODE>`, printed with
the canonical rules of section 7. A malformed file (outside the conformance
corpus) exits with status 2 and a message on stderr.

| Module | Content |
|---|---|
| `zint.ml` | exact integers (sign and magnitude, base 10^4), the coefficient domain |
| `zint_selftest.ml` | its selftest: properties against native int, identities on big values, values fixed with bc |
| `selftest/` | lane-private witnesses beyond the shared corpus (2^128 forms, near-cancellation, unrepresentable natural) |
| `ast.ml` | sources, sets, forms, types, heads, expressions, items |
| `reader.ml` | lexer and recursive-descent parser for the wire grammar |
| `lint.ml` | global Knight consistency, items in file order, the run; printing |
| `sc_lint_ml.ml` | driver |
