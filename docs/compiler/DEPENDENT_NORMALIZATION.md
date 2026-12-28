<!-- docs:meta
topic_id: repo.docs.compiler.dependent-normalization
authority: repo_only
audience: contributors
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.compiler.dependent-normalization
-->

# Demand-driven normalization in the dependent checker

The compiler imports `self-hosted/check/dependent.sio`. The tests here
exercise that module directly. They establish no new source syntax or
general theorem about dependent types in the front end.

A head step handles substitutions, applications of a known lambda,
projections from a pair, a known conditional, and primitive operations on
literals. If the head is blocked, the evaluator descends into a demanded
operand. For a binary operation it first needs the left literal and then
the right literal. For an application it needs the function. For an
if-expression it needs the condition. It preserves the unchosen branch.
A free variable can leave the whole expression stuck.

The explicit stack holds a parent index and one direction bit per frame.
The 4,096 entries match the existing term arena. Changed paths are rebuilt
with new nodes, so normalizing one expression does not overwrite a shared
subterm. Allocation failure returns the invalid term ID. Normalization
with zero fuel returns the original term. Every successful head rewrite
spends one unit from a shared counter. Exhaustion can return a partial
term. For example, the two occurrences of `(2+3)` in `(2+3)*(2+3)`
each cost one step. The multiplication costs a third step.

Run `bash scripts/ci/dependent_normalization_gate.sh` with the pinned Lean
toolchain and qemu-aarch64. It compiles a temporary copy of the checker
unit with a test entry point to access its private functions. It exercises
70 existing tests and 12 boundary checks on each Linux target. The replay
compares 289 pairs from −8 through 8 against Lean. The four theorems in
`formal/DependentNormalization.lean` concern the pure binary arithmetic
fragment with representable results. They do not cover heap allocation,
substitution or the machine implementation of arithmetic.
