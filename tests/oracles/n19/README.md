# N-19 witnesses (phase 1)

Claim: question-relative symmetry groups (meaningfulness as invariance).
Predictions were written before this code: `claude/backlog/2026-12-02-N-19-witnesses-prediction.md`
in the project (with pre-result amendments A1–A4).

| File | Role | Build / run |
|---|---|---|
| `n19_witness.sio` | Sounio instrument (W1 time zone, W2 Cockcroft–Gault bridge, W3 PHQ-9 ordinal group) | `SOUNIO_SOUC_ENGINE=madaros bin/souc compile tests/oracles/n19/n19_witness.sio -o n19_sio && ./n19_sio` |
| `n19_twin.cpp` | C++23 numerical twin | `g++ -std=c++23 -O2 -ffp-contract=off -fno-fast-math n19_twin.cpp -o n19_twin` |
| `N19Oracle.hs` | Haskell semantic oracle (Safe Haskell; exact Rational band check on stderr) | `ghc -O2 N19Oracle.hs -o n19_oracle` |
| `n19_twin.fsx` | F# twin for the scaling row (units of measure) | `dotnet fsi n19_twin.fsx` |
| `n19_units_refuse.fsx` | F# compile-time refusal (must fail with FS0001) | `dotnet fsi n19_units_refuse.fsx` |
| `formal/lean4/SounioMeaningfulOrdinal.lean` | Lean theorem (ordinal group) | `lean SounioMeaningfulOrdinal.lean` |

The Sounio, C++23 and Haskell outputs are byte-identical; the F# W2 line equals the others'.
Recorded on 2026-12-02 (x86-64, Madaros v0.80.0 committed ELF `f0d1df24…`):
output sha256 `0e9e5d51c65fbfff22e7b2906fd72bda37b5028fe89d35c70ee1f7af335280f6`.

This is an instrument, not the type checker. The checker-level predictions
(the checker refuses a server-zone dependence; refuses the PHQ-9 total-score
threshold under the ordinal group) are phase 2.
