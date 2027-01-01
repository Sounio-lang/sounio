<!-- docs:meta
topic_id: repo.docs.llm-guide.error-catalog
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.llm-guide.error-catalog
-->

# Diagnose and repair Sounio failures

Read a failure as **engine + adapter + stage + complete message + code + source
revision**. The same number can identify different failures on different
routes. An editor's synthesized diagnostic is not necessarily a compiler code.

This guide inspects source at
`f5b2c5850be9f3d3995719ffcade44a6d851658a`. It does not run the listed
fixtures, certify every guard, or establish a global error-code namespace.
This is a source-inspected edition; structural checks and execution receipts
remain separate. The [diagnostics chapter](../spec/2026-10/09-conformance-diagnostics-and-compatibility.md)
defines the evidence boundaries. Use the [complete example atlas](examples.md)
for full positive programs and intentional refusal witnesses, with their
manifest/profile qualifications.

## Start with the deciding route

| Route | What actually decides the result | First source to inspect |
| --- | --- | --- |
| Public default `bin/souc check` | Madaros resolution followed by the selected wrapper/raw artifact; the modular wrapper requests raw `--check`. | [bin/souc](../../bin/souc), [bin/madaros](../../bin/madaros), [main.sio](../../self-hosted/compiler/main.sio), and the artifact/build receipt. |
| Explicit `lean_single` through `bin/souc check` | The adapter invokes the seed's positional compiler with a temporary output. This can reach native compilation. | [bin/souc](../../bin/souc) forced-engine branch and [lean_single.sio](../../self-hosted/compiler/lean_single.sio). |
| Modular parser compatibility refusal | The parser can emit a code and recover enough to find more errors. Recovery does not make the source valid. | [stmts.sio](../../self-hosted/parser/stmts.sio), [types.sio](../../self-hosted/parser/types.sio), and [exprs.sio](../../self-hosted/parser/exprs.sio). |
| Modular type/effect/ownership refusal | The particular checker entrypoint reached from preflight; inspect its caller as well as the message table. | [check.sio](../../self-hosted/check/check.sio), especially `print_error_message`, dedicated reporters, and call sites. |
| Native lowering, emission, linking, or execution | The requested backend and target after any frontend checks; a different stage can expose an independent defect. | [main.sio](../../self-hosted/compiler/main.sio), [lower.sio](../../self-hosted/ir/lower.sio), the named backend, and fresh output. |
| MCP/editor presentation | Normalization and fallback parsing can alter the code, span, severity view, or classification. | [MCP diagnostics](../../tools/mcp/sounio_mcp/diagnostics.py), [check adapter](../../tools/mcp/sounio_mcp/check.py), and [LSP text parser](../../tools/lsp/parse_diagnostics.sh). |

The [canonical test suite](../../scripts/run_sio_test_suite.sh), its
[implementation](../../scripts/dev/run_sio_test_suite.sh), the
[conformance runner](../../scripts/ci/serious_language_conformance_gate.sh), and
[MCP test tool](../../tools/mcp/sounio_mcp/test.py) are different dispatchers.
In the conformance runner both `check-fail` and `compile-fail` call `check`.
MCP also checks its recognized negative cases. These labels alone establish
neither a parser-only failure nor a native emission attempt. A library module
without `main` should normally be checked or exercised through its driver;
requesting execution can create an unrelated entrypoint failure.

### Preserve this evidence before editing

1. Record source path/hash, imports, revision/dirty source state, compiler
   artifact/hash/build receipt, engine, adapter, target, and stdlib.
2. Save the exact invocation, exit status, and both complete streams. Inspect
   messages before the final “preflight failed” or “type checking failed”
   summary; the summary usually names a consequence.
3. Identify the earliest cause and its stage. Verify the enclosing module and
   callee declaration; a source span without file identity may be insufficient.
4. Reproduce on the same profile and make one justified edit. Keep the
   requirement, expected output, and semantic invariants fixed.
5. Recheck, then verify the requested behavior or named refusal. Acceptance by
   another engine is separate comparative evidence. Stop and retain a
   reproducer for an unsupported operation or compiler defect.

Do not remove effects, type annotations, constraints, uncertainty, or provenance
to make the diagnostic disappear. Do not lower precision, change algebra,
weaken expected results, or disable a checker. A negative test must fail for
the intended cause; missing tools, timeouts, unsupported imports, and crashes
do not satisfy its semantic refusal contract.

## Common syntax mistakes and misleading old advice

Use [syntax and modules](../spec/2026-10/01-lexical-syntax-and-modules.md)
and the actual parser before turning a historical workaround into a rule.

| Symptom | Genuine cause to investigate | Safe repair and existing source candidate |
| --- | --- | --- |
| `let mut` rejected | Mutable bindings use `var`; the compatibility parser recognizes the foreign spelling to diagnose it. | Change binding syntax while preserving its type and intended mutability. Inspect [parser_rust_let_mut.sio](../../tests/compile-fail/parser_rust_let_mut.sio). |
| `&mut T` rejected | Exclusive references use `&!T`; a shared `&T` cannot replace an exclusive capability. | Match parameter and call-site borrow to the required capability. Inspect [parser_rust_mut_ref.sio](../../tests/compile-fail/parser_rust_mut_ref.sio). |
| Macro-like `ident!(...)` rejected | A foreign macro call was written instead of an ordinary declared function call. | Look up the real function signature; deleting `!` does not create a missing API. Inspect [parser_rust_macro.sio](../../tests/compile-fail/parser_rust_macro.sio) and [parser_rust_macro_path_qualified.sio](../../tests/compile-fail/parser_rust_macro_path_qualified.sio). |
| `#[...]` rejected | The Rust-attribute compatibility refusal does not define Sounio annotation syntax. | Use only the annotation form supported for that item. Inspect [parser_rust_attribute.sio](../../tests/compile-fail/parser_rust_attribute.sio). |
| Unexpected unit or tail result | A final expression, explicit return, or branch differs from the declared result. | Compare every return path. “No semicolons anywhere” is false: array syntax contains `;` and the modular statement parser handles optional semicolons. Do not remove punctuation mechanically. |
| Failure near unary minus | Operand type, parser route, or lowering may be at fault. | `parse_prefix` in [exprs.sio](../../self-hosted/parser/exprs.sio) handles unary minus. Inspect [kl1_unary_type_errors.sio](../../tests/compile-fail/kl1_unary_type_errors.sio); do not impose a language-wide `0 - x` rewrite. |
| Failure near a closure or generic application | Specialization, captures, effect inference, a higher-order call, or representation may be unsupported. | Current source has generics and closures. Compare [generic_struct_basic.sio](../../tests/run-pass/generic_struct_basic.sio), [generics_multi_param.sio](../../tests/run-pass/generics_multi_param.sio), and [closure_effect_infer_auto.sio](../../tests/run-pass/closure_effect_infer_auto.sio); preserve profile boundaries. |
| Compound assignment rejected by the seed | A seed compatibility limit differs from the modular assignment parser. | Inspect the actual `E260` message. A profile-specific explicit assignment may be appropriate; it is not a ban throughout Sounio. |

The old local headings `E01`, `E02`, and so on were tutorial mistake numbers,
not stable compiler identities. Descriptive sections avoid confusing them with
actual `E001` and similar codes.

## Types, names, calls, and returns

These are **modular checker message identities** from `print_error_message`,
not universal meanings across engines.

| Diagnostic | Cause | Repair that preserves the contract |
| --- | --- | --- |
| `E001`, `E002`, `E003` | Binding mismatch, assignment mismatch, or mutation of an immutable binding. | Trace declared and inferred types. Use `var` only for intended mutation; do not widen types merely to suppress a mismatch. Check whether `E001` was synthesized first. |
| `E004`, `E005`, `E048`–`E051` | Operator incompatible with its operands. | Select an operation defined for the types. An `as` cast is not a universal conversion and must not erase epistemic or precision information. |
| `E006`, `E007`, `E008`, `E009`, `E010`, `E018` | Non-boolean condition, differing branch types, wrong return, argument type, arity, or match-arm result. | Compare the declaration with the entire call or branch. Fix argument order/count and the wrong expression; do not change the function contract by guesswork. |
| `E011`–`E017`, `E020`, `E046`, `E047` | Wrong receiver, member, index, aggregate field, element type, or tuple position. | Read the complete definition and initializer. The modular index message requires an integer; it does not mandate `usize` for every index. |
| `E175`–`E177`, `E259` | Access through a private function, constructor, or field boundary. | Use the public API or request an authorized API change. Renaming a qualifier does not grant visibility. |
| `E213`, `E216` | Tuple destructuring arity mismatch or an infinitely recursive type. | Match the tuple shape; for recursion, inspect permitted representation/indirection. Do not invent a supported heap abstraction. |
| `E263` | A qualified call's module name collides with an unrelated method identity. | Inspect imports and declarations; use an existing unambiguous API or report the boundary. More qualification is not an automatic fix. |
| `E264` | The selected native representation cannot preserve a payload-bearing enum use. | Preserve data and meaning. Change representation only through an authorized review, or report an unsupported-profile result. |
| `E277`–`E280` | Payload-enum constructor or pattern arity, `==` on a payload enum, or an enum match that misses a variant. | Match the variant declaration (docs/compiler/ENUM_PAYLOAD_LAYOUT.md); compare with `match`; add the missing arms or a final `_`. |
| `E270` | `as string` is being used as numeric/bool/char formatting. | Use a real formatting or typed-printing API after inspecting its implementation/profile support. Do not reinterpret a scalar as a string pointer. |

Existing negative witnesses include
[condition_not_bool.sio](../../tests/ui/type/condition_not_bool.sio),
[if_branch_mismatch.sio](../../tests/ui/type/if_branch_mismatch.sio),
[array_index_type.sio](../../tests/ui/type/array_index_type.sio),
[tuple_destructure_arity_mismatch.sio](../../tests/compile-fail/tuple_destructure_arity_mismatch.sio),
and [cast_float_as_string_print_refused_issue_2354.sio](../../tests/compile-fail/cast_float_as_string_print_refused_issue_2354.sio).
Read annotations; source presence is not a fresh passing result.

An unresolved name is not evidence that forward declarations are prohibited.
Read import loading, spelling, visibility, receiver type, and the call signature.
The seed's `E200` undefined-identifier identity collides with the modular
message for a `Forgettable` effect obligation.

## Effects: repair the obligation, not the symptom

`E035` is actively represented in modular source. The checker includes
`report_effect_error_from`, `check_callee_effects`, and dedicated mutation/effect
checks; effect-name admission is also checked. The July 2026 claim that
default `check` never enforces effects is historical, not current guidance.
The [bounded conformance receipt](../spec/2026-10/15-bounded-conformance-receipt.md)
records a separately executed profile and an effects-negative case. That
receipt does not establish every trigger on every installed binary.

Read the diagnostic's enclosing function, `missing:` list, and `required by`
callee when present. Compare the callee's actual effect row with the caller's
permitted row, including function-valued arguments and closures. Add only the
required, justified effects at the correct boundary and propagate obligations
to affected named callers. Moving an operation to a permitted effectful boundary
is an alternative only when it preserves the task's behavior.

Mutation generation has operation-specific rules. The checker introduces `Mut`
for a store through an exclusive reference; that does not justify the old
blanket claim that every local `var` declaration/reassignment requires `Mut`.
Inspect [effect_mut_generated_at_excl_ref_store.sio](../../tests/compile-fail/effect_mut_generated_at_excl_ref_store.sio)
and the [effects chapter](../spec/2026-10/03-effects-handlers-and-concurrency.md).
Determine the effect from the actual builtin/checker path rather than assigning
`Panic` to every index or cast by analogy.

| Diagnostic or message | Cause and safe response | Existing source witness |
| --- | --- | --- |
| `E035`: missing effects | A checked body/call requires effects absent from its permitted row. Repair the named obligation and recheck callers. | [effect_missing.sio](../../tests/compile-fail/effect_missing.sio) and [effect_superset_ok.sio](../../tests/run-pass/effect_superset_ok.sio). |
| `E246`: unknown effect | A spelling is neither a supported builtin nor an admitted declared effect on this route. Verify the declaration/registry. | [effect_unknown_name_refused.sio](../../tests/compile-fail/effect_unknown_name_refused.sio). |
| `E246`: ninth distinct effect dropped | The selected representation has eight signature slots and refuses overflow. Do not drop necessary obligations or add a blanket “all effects” row. | [effect_ninth_slot_refused.sio](../../tests/compile-fail/effect_ninth_slot_refused.sio). |
| `E053`: closure effect uncertainty | A particular higher-order boundary cannot establish permitted effects. Inspect inference and the receiving function type. | [closure_effect_escape.sio](../../tests/compile-fail/closure_effect_escape.sio). |
| `E070` or `E253` in a kernel | Forbidden kernel effects or non-unit return on the inspected modular route. Move host operations to a justified host boundary. | [check.sio](../../self-hosted/check/check.sio) and [targets chapter](../spec/2026-10/06-execution-memory-and-targets.md). |
| `E201`–`E207` capability effects | A type-specific `ZD` or additional effect boundary is unsatisfied. Inspect the type/reporter before changing the signature. | [check.sio](../../self-hosted/check/check.sio) capability checks. |

Declaring an effect permits an operation at a typed boundary; it does not supply
an implementation, runtime witness, scientific guarantee, or proof. Diagnostic
prose about capability guarantees is not independent mathematical or security
evidence.

## Ownership, aliases, and mutation

The modular `E037`/`E038` messages distinguish an active exclusive borrow from
conflicting outstanding borrows. `E039` reports reuse of a linear value and
`E040` can report failure to consume it. Inspect control-flow paths and capture
behavior; copying the handle, adding a dummy use, or discarding it can violate
the resource contract.

`E267` refuses assignment through a shared reference, including relevant
auto-dereferenced field/index forms. Changing a shared parameter to exclusive
changes its API and caller obligations; do so only for intended and permitted
mutation. Scope or release a borrow using an existing supported pattern.

Start with paired
[borrow_call_conflict_explicit.sio](../../tests/compile-fail/borrow_call_conflict_explicit.sio)
and [borrow_call_explicit_release.sio](../../tests/run-pass/borrow_call_explicit_release.sio).
For mutation that compiles but is not observable, inspect value layout,
copying, aliasing, and the actual engine. Wrapping every array in a struct
was an interpreter-specific workaround, not a language rule or native guarantee.

`E232` names a shallow array-copy hazard when one local initializes two fields.
Preserve the required sharing or independence explicitly. Do not rewrite a
data structure without checking caller-visible behavior.

## Knowledge, uncertainty, provenance, and refinements

Read the [epistemic chapter](../spec/2026-10/04-knowledge-uncertainty-and-provenance.md)
before modifying these contracts. A convenient scalar replacement can erase
the very information the program must preserve.

| Diagnostic or family | What to establish | Safe response |
| --- | --- | --- |
| `E170`, `E171` | Which extraction/access or cast crosses the epistemic boundary on this route. | Keep `Knowledge<T>` through computations where possible. Use an implemented, justified extraction boundary with required `Epistemic`; never cast away the wrapper. |
| `E036`, `E214`, `E215` | The actual confidence/completeness or observation requirement for that engine. | Repair missing evidence or incorrect flow. Lowering a threshold or inventing confidence changes the requirement. |
| `E230`, `E236` | Shared noise/source lineage or a reused correlated binding, and the operation's independence assumption. | Preserve correlation and variance. Do not duplicate measurements, strip wrappers, or assert independence. `Correlated` is not a numerical implementation or covariance proof. |
| `E178`, `E179` | Noise-source or source-set tracking capacity was exhausted. | Retain the refusal and investigate the supported workload/representation. Disabling tracking changes the claim. |
| `E303`, `E304` | Native GUM lowering exhausted its 64-channel budget, or explicit correlation needs a channel outside indexes 0 through 63. | These lowering limits differ from the checker's noise-symbol limit (`E178`). Preserve the refusal; dropping sources or covariance would understate uncertainty. |
| `E243` | A required compile-time correlation coefficient was supplied as an unsupported runtime expression. | Use evidence-supported metadata in a supported representation; substituting zero asserts a different model. |
| `E244`, `E265` | Argument provenance or temporal validity fails the parameter's requirement. | Repair custody/validity at its real source or supply a satisfying value. Renaming a provenance tag/date is not evidence. |
| Modular `E042`, `E052`; seed `E208`/`E209` | A refinement is violated or cannot be established. | Inspect the predicate, supported guard/proving path, and exact caller/return. Do not weaken the predicate to accept an invalid value. |
| `E269` | The profile refuses a `where` refinement on `Knowledge<T>` because it would otherwise be ignored. | Both satisfying and violating values can be refused for unsupported enforcement. Preserve the predicate and report the boundary. |

Existing sources include
[knowledge_no_silent_unwrap.sio](../../tests/compile-fail/knowledge_no_silent_unwrap.sio),
[ns_add_shared_source_rejected.sio](../../tests/compile-fail/ns_add_shared_source_rejected.sio),
[ns_add_via_identity_rejected.sio](../../tests/compile-fail/ns_add_via_identity_rejected.sio),
and paired
[valid-value E269 refusal](../../tests/compile-fail/knowledge_where_refinement_refused_valid_2753.sio)
and [invalid-value E269 refusal](../../tests/compile-fail/knowledge_where_refinement_refused_invalid_2753.sio).
These are source-selected candidates, not calculations performed here.

`E245` is a separate modular boundary for arithmetic between two
`Knowledge<T>` values. `+ - * /` over two `Knowledge<f64>` operands that are
bound names, calls or nested binaries of those now lowers on Madaros
(first-order GUM variance, minimum confidence;
[madaros_knowledge_binary_arith.sio](../../tests/run-pass/madaros_knowledge_binary_arith.sio)),
so E245 remains for `%`, non-f64 payloads and every other operand shape. Adding effects or repairing lineage does not supply
missing lowering. Inspect
[knowledge_binary_arith_has_no_lowering.sio](../../tests/compile-fail/knowledge_binary_arith_has_no_lowering.sio)
and its engine requirement. A seed implementation or a library struct named
`Epistemic` is a different route and must not be substituted silently.

For `.value`, inspect the actual receiver type and extraction path. A plain
library struct field does not automatically acquire the builtin `Knowledge`
gate because its field has the same name. Absence of a diagnostic also does
not prove that epistemic meaning survived lowering.

### E361: fusion after selection (Madaros)

In the [refusal example](../../tests/compile-fail/adr040_e361_post_selection_unconditioned_fusion.sio),
`fx` and `fy` share an error source. Choosing `fx` only above a threshold
can shift the mean error as well as the covariance. Leaving the branch
does not make `fuse_seq(chosen, fy)` unconditional again.
The [checker](../../self-hosted/check/check.sio) tracks selection on the
operands in `epi40_check_fusion_operand_inplace`.

From the repository root with bundled Linux x86-64 Madaros, expect the
first command to **fail** with `error[E361]` (post-selection unconditioned
fusion, exit 1). Run the second separately; it should print
`ADR040_NATIVE_EPISTEMIC_PASS` and exit 0.

```bash
./bin/souc check tests/compile-fail/adr040_e361_post_selection_unconditioned_fusion.sio
```

```bash
./bin/souc run tests/run-pass/adr040_native_selective_anytime_rung3.sio
```

The [passing controls](../../tests/run-pass/adr040_native_selective_anytime_rung3.sio)
use independent follow-up measurements or, for a supported threshold model,
`selective_fuse_polyhedral`. Source labels alone cannot make real measurements
independent. See the [migration guidance](../RELEASE_POLICY.md#epistemic-refusals).

## Precision, algebra, unsupported operations, and resources

A refusal can protect against silent corruption. Treat these as operation-specific
implementation limits until the requested path has evidence.

| Diagnostic | Interpretation on the inspected route | Safe next step |
| --- | --- | --- |
| `E247` | Invalid encoded `ZD` sedenion-pair locus shape. | Correct the malformed locus from its declaration/source convention; preserve the algebra. |
| `E248` | A particular wide-float value conversion lacks implementation. | Preserve required `f128`/`f256` identity and report the conversion boundary. Inspect [f128_cast_to_f64_unimplemented.sio](../../tests/compile-fail/f128_cast_to_f64_unimplemented.sio). |
| `E249` | Retained V0-A reservation identity, with no live modular parser emitter in the inspected V0-B source. | Inspect the emitted diagnostic and specific operation/profile. Do not infer that all wide types are unavailable. |
| `E250` | A called `extern "C"` function lacks implementation on the selected native path. | Distinguish declaration from call. Use only an implemented call or report missing backend integration. |
| `E251`, `E252` | Refused algebra-dependent variance shortcut or unjustified reassociation strategy. | Preserve variance, multiplication law, order, and parenthesization. Review the model/implementation contract. |
| Modular `E221` | Historical: tan, atan, tanh, asin, acos were bound but lacked native emission. They are emitted now (`native::math_trans`) and the check is gone. | A math name bound for checking but not emitted would now compile to an illegal instruction; add the emitter before binding. |
| Seed/codegen `E217`–`E223` | Body-span, return/pass-layout, unresolved-call, entrypoint, or capacity failures in published identities. | Check syntax/declarations and the deciding backend. Internal invariants need a reproducer and compiler repair. |
| `E224`–`E229`, `E258`, explicit overflow | Import/readability, source/token/name capacity, or truncation refusal on the emitting route. | Verify the real dependency and path. Arbitrarily shortening literals or identities changes the program. |

The [numeric specification](../spec/2026-10/05-numerics-units-and-algebra.md)
documents selected wide-operation paths. Several old negative fixtures for
V0-A `E249` are ignored as superseded: read their annotations before
presenting them as current requirements. Do not demote a precision-sensitive
task to `f64` to bypass a refusal.

For ontology/causal failures, inspect the actual graph/class and rule.
Modular `E286`, `E150`–`E152`, `E261`/`E262` name ontology obligations
on relevant paths; `E067`/`E068` and `E254`–`E257` concern causal-query
or independence boundaries where wired. A fabricated node or weakened graph
does not repair the original model. A compiler check is not empirical causality.

Madaros reserves `E041` for **unit mismatch**. The scoped registry entries in
[`diagnostics/mod.sio`](../../self-hosted/diagnostics/mod.sio) and the explanations
below agree with its checker and parser. `W041` is a separate warning code.
The audit reserves `E285` for #3549 (dimensionless transcendental arguments)
and `E301` for #3548 (unit-registry exhaustion); this remap uses `E286`–`E288`.
The legacy engine selected by `SOUNIO_SOUC_ENGINE=lean_single` retains `E041`
for Rust `&mut` syntax and `E001` for a unit mismatch in a `let` binding; it
does not implement the same ontology validation. Aligning that engine requires
a separate source change and an ADR-031 R3 seed refresh.

## Known identity collisions and remaps

Use the full message and emitting stage. These observations do not allocate
or rename codes.

| Code encountered | Distinct identities to distinguish |
| --- | --- |
| `E006`, `E007`, `E008` | Seed: arity / local capacity / global capacity. Modular: boolean condition / branch type / return type. |
| `E035` | Modular and seed effect reporters exist. The MCP resource titles it “Recursive type rejected,” which does not describe the current effect reporter. |
| `E036` | Seed observation-boundary identity versus modular confidence bound. |
| `E040` | Parser/seed `let mut` refusal versus modular linear-consumption checks. |
| `E041` | Madaros: unit mismatch. Legacy `lean_single`: `&mut` syntax refusal (unit mismatch in a `let` uses `E001`). Madaros uses `E286` for ontology weakening and `E287` for `&mut`; the registry uses `E288` for use-after-move. |
| `E042`, `E043` | Parser/seed attribute or macro refusal versus modular refinement or unit-conversion identity. |
| `E070`, `E072` | Historical kernel explanations coexist with other checker identities. Current modular kernel return refusal is `E253`; modular `E072` names a malformed conditional-independence claim. |
| `E200`, `E221` | Seed undefined identifier / missing main versus modular `Forgettable` effect obligation / missing native math implementation. |

The [remap gate](../../scripts/ci/diagnostic_remap_2170_gate.sh) retains seed
`E208`/`E217`/`E218`/`E219` and assigns the unrelated modular identities to
`E247`/`E248`/`E249`/`E250`. The old table pairing those as current collisions
was stale. `E249` is catalog-only in that gate: a message arm is not an emitter.

The [identity ratchet](../../scripts/ci/diagnostic_identity_gate.sh) scans
message tables, direct prints, and this page's published namespace rows.
Known remaining collisions are permitted up to explicit ceilings; a pass
does not prove that every code has one meaning.

## Diagnostic transport is not the compiler verdict

The MCP [check implementation](../../tools/mcp/sounio_mcp/check.py) requests
`check <source> --json`. Its [normalizer](../../tools/mcp/sounio_mcp/diagnostics.py)
accepts JSON diagnostics or scans stdout/stderr for lines containing “error”
or “warning.” A well-formed adapter envelope does not establish native JSON
support.

- JSON/LSP ranges are zero-based; MCP `line`/`column`/`span` are one-based.
  Preserve the original range, URI, and raw streams.
- Text fallback recognizes limited location wording and can use line 1,
  column 1. Offsets without a file identity are not exact editor locations.
- Missing paths, resolver failures, timeouts, and unclassified nonzero exits
  can become synthetic `E001`. A suggested type fix may be irrelevant.
- `valid` requires an empty diagnostic list and exit zero; a warning prevents
  this adapter's next step. A warning is not automatically a compiler error.
- Schema `sounio.diagnostic.v1` validates shape, not attribution, parser
  completeness, or checking-route coverage.
- Outer `isError: false` can accompany a failed tool result. Inspect
  `structuredContent`, `valid`/`status`, return code, and streams.
- `sounio_compile` tests nonempty output and no timeout when forming `status`;
  its success predicate does not require return code zero. Inspect that code,
  diagnostics, fresh artifact identity, and target format.
- `sounio_run` checks first, then separately calls `run`. A subsequent compile
  refusal is classified as `runtime_error` on nonzero exit; execution may
  never have begun.

The check result does not report a resolved raw compiler path/hash or stdlib
identity. Retrieve those through a separate receipt in the server's actual
environment. Moreover, `run.py` calls its initial check without the per-call
`env` overrides, then applies those overrides to the later `run` command.
Compiler/profile overrides can produce different checking and execution
profiles. Keep those settings identical server-side and record the environment
externally. If agreement cannot be established, label the identity unknown or
the profiles separate and repeat CLI check plus run on one known profile.
Normalized MCP diagnostics alone do not establish conformance.

The MCP [test tool](../../tools/mcp/sounio_mcp/test.py) reads only the first
20 lines of annotations and a subset of canonical metadata. It lacks full
`requires`, `known-failure`, and `typecheck-fail` admission semantics. An
`error-pattern` can route a fixture to `check`, but does not identify its engine.
Its check-only success predicate uses absence of parsed diagnostics without
requiring exit zero and no timeout. Its negative predicate checks diagnostics
and an optional substring rather than the full conformance exit/stage contract.
Its `expect-stdout` assertion is a substring check. Use the canonical suite or
named gate when these distinctions matter.

The [tool tests](../../tools/mcp/tests/test_tools.py) and
[protocol tests](../../tools/mcp/tests/test_protocol.py) assert selected tool,
schema, discovery, and SDK properties. Their source does not establish all
profile, severity, transport fallback, or negative-case boundaries above.

## Maintaining the explanation pages

There are three separate surfaces:

1. Compiler/parser emitters and focused tests establish source behavior;
   current receipts establish what actually ran.
2. Committed [explanations/](explanations) pages are historical Markdown of
   differing ages and engine assumptions. Illustrative fragments and
   recommendations require profile-specific review.
3. MCP resources are rendered by
   [errors_catalog.py](../../tools/mcp/sounio_mcp/errors_catalog.py) from its own
   `ERROR_CATALOG`, not from those Markdown files.

No checked-in regeneration command for the entire `explanations/E*.md` set was
identified in this inspection. No `souc explain` route was found in the inspected
public launcher dispatch. Do not invent a regeneration or explain command.
Reading `sounio://errors/<CODE>` renders the static catalog again; it does
not refresh the meaning from compiler source.

To refresh an explanation safely:

1. Pin revision, profile, emitter, dispatch/caller, and test annotations.
   Find every identity using that code, including direct prints.
2. Compare fresh messages with the proposed text and source traces. Old
   line numbers drift. Mark retired emitters and preserve engine distinctions.
3. Update only approved Markdown/catalog entries and governance metadata.
   Check copied full-program markers against the atlas manifest; a fragment
   is not an executable example.
4. Review positive/refusal witnesses in the authorized environment and retain
   identities/results. A timeout, missing tool, or wrong engine is not the
   intended refusal.
5. Re-read the affected resource/page, check links and metadata, and report
   which surfaces changed versus remain stale.

Relevant checks, **listed rather than executed by this guide**:

| Check | What it establishes | Qualification |
| --- | --- | --- |
| `node scripts/docs/check_docs_registry.mjs` | Registry, metadata, and selected local-link consistency. | Does not validate Sounio execution or scientific meaning. |
| `node scripts/docs/validate_language_spec.mjs` | Edition structure and source/evidence reference consistency. | Does not establish a compiler result. |
| `scripts/ci/diagnostic_remap_2170_gate.sh` | Static mappings and mutation controls; optional live `--souc` path. | Success without `--souc` is explicitly not live evidence. |
| `scripts/ci/diagnostic_identity_gate.sh` | Namespace ratchets and extraction controls. | A passing ceiling is not per-code semantic verification. |
| `tools/mcp/tests/test_tools.py`, `test_protocol.py`, `test_loop.py` | Selected direct-tool, schema, protocol, deterministic-loop assertions. | This page claims no test execution or model benchmark. |

The diagnostic shell gates contain Python helpers and the MCP loop recipe
calculates benchmark aggregates in Python. They are inventory references,
not permission to bypass ADR009. Use an authorized path for numerical
verification or disclose the execution constraint before running it.

Unresolved contradictions are recorded in the
[diagnostics audit](reviews/diagnostics-audit.md). Use that bounded inventory
rather than rewriting all explanations at once.

## Published namespace index

The table preserves published identities and links for discovery and the
identity ratchet's input format. **This is historical namespace data, not a
universal current-route lookup.** Route-specific sections above supersede its
gloss when they differ. In particular, `E249` is retired on the inspected
modular parser path, several low-numbered identities collide, and a linked
page is not a fresh execution receipt.

| Code | Component | Severity | Gloss | Explanation |
|------|-----------|----------|-------|-------------|
| E000 | legacy | error | Unclassified error (legacy — no code assigned) | — |
| E001 | type-checker | error | Type mismatch / linear constraint violation | [E001.md](explanations/E001.md) |
| E006 | type-checker | error | Arity mismatch — wrong number of arguments | [E006.md](explanations/E006.md) |
| E007 | codegen | error | Too many local variables in function | [E007.md](explanations/E007.md) |
| E008 | codegen | error | Too many globals | [E008.md](explanations/E008.md) |
| E035 | type-checker/effects | error | Effect not declared in function signature | [E035.md](explanations/E035.md) |
| E036 | type-checker/effects | error | Unobserved\<T\> crosses observation boundary without Observe | [E036.md](explanations/E036.md) |
| E040 | parser/compat | error | Rust `let mut` — use `var` instead | [E040.md](explanations/E040.md) |
| E041 | type-checker/units | error | unit mismatch | [E041.md](explanations/E041.md) |
| E042 | parser/compat | error | Rust attribute `#[...]` not valid in Sounio | [E042.md](explanations/E042.md) |
| E043 | parser/compat | error | Rust macro `ident!(...)` not valid in Sounio | [E043.md](explanations/E043.md) |
| E067 | type-checker/epistemic | warning | Potential confounding in epistemic model | [E067.md](explanations/E067.md) |
| E070 | type-checker/kernel | error | IO or Mut effect in kernel function | [E070.md](explanations/E070.md) |
| E072 | type-checker/kernel | error | Kernel function must return unit `()` | [E072.md](explanations/E072.md) |
| E170 | type-checker/epistemic | error | `.value` on `Knowledge<T>` requires `with Epistemic` | [E170.md](explanations/E170.md) |
| E171 | type-checker/epistemic | error | Cannot cast epistemic type to its inner type | [E171.md](explanations/E171.md) |
| E200 | lean_single/resolve | error | Undefined identifier | — |
| E178 | type-checker/epistemic | error | noise-source capacity exceeded: more independent measurement sources than the noise-symbol domain can represent | — |
| E179 | type-checker/epistemic | error | noise-set interning table exhausted: too many distinct source-sets in one checker run | — |
| E188 | lean_single/chemistry | error | reaction does not balance for an element: the left and right sides of a `reaction` literal carry different counts of that element (the note line gives both) | — |
| E189 | lean_single/chemistry | error | reaction does not balance in charge: the summed charges of the two sides of a `reaction` literal differ (the note line gives both) | — |
| E190 | lean_single/chemistry | error | unknown element symbol in a `reaction` literal: the symbol is not in the checker's periodic table | — |
| E201 | type-checker/zero-divisor | error | `ExactlyPrivate<T>` requires `with ZD` | [E201.md](explanations/E201.md) |
| E202 | type-checker/zero-divisor | error | `Editable<T>` requires `with ZD` | [E202.md](explanations/E202.md) |
| E203 | type-checker/zero-divisor | error | `CapabilityGated<T>` requires `with ZD` | [E203.md](explanations/E203.md) |
| E204 | type-checker/zero-divisor | error | `Composable<T>` requires `with ZD` | [E204.md](explanations/E204.md) |
| E205 | type-checker/zero-divisor | error | `Audited<T>` requires `with ZD, Witness` | [E205.md](explanations/E205.md) |
| E206 | type-checker/zero-divisor | error | `Revivable<T>` requires `with ZD, Temporal` | [E206.md](explanations/E206.md) |
| E207 | type-checker/zero-divisor | error | `Interpretable<T>` requires `with ZD` | [E207.md](explanations/E207.md) |
| E208 | type-checker/refinement | error | refinement type violation — integer value violates predicate | [E208.md](explanations/E208.md) |
| E209 | type-checker/refinement | error | refinement type violation — f64 value violates predicate | [E209.md](explanations/E209.md) |
| E210 | type-checker/algebra | error | algebra property violation | [E210.md](explanations/E210.md) |
| E211 | type-checker/study | error | study block requires at least one hypothesis | [E211.md](explanations/E211.md) |
| E212 | type-checker/algebra | error | Hessian AD over a non-associative algebra | [E212.md](explanations/E212.md) |
| E213 | type-checker/destructure | error | tuple destructure arity mismatch | [E213.md](explanations/E213.md) |
| E214 | type-checker/epistemic | error | confidence gate violation | [E214.md](explanations/E214.md) |
| E215 | type-checker/epistemic | error | EpistemicComplete violation | [E215.md](explanations/E215.md) |
| E216 | type-checker/recursive-type | error | infinite recursive type | [E216.md](explanations/E216.md) |
| E217 | codegen | error | invalid function body span | [E217.md](explanations/E217.md) |
| E218 | codegen | error | tail type mismatch | [E218.md](explanations/E218.md) |
| E219 | codegen | error | function pass mismatch | [E219.md](explanations/E219.md) |
| E220 | codegen/linker | error | unresolved function body for call target | [E220.md](explanations/E220.md) |
| E221 | codegen/linker | error | no main function | [E221.md](explanations/E221.md) |
| E222 | codegen | error | code buffer overflow | [E222.md](explanations/E222.md) |
| E223 | codegen/pe | error | too many ExitProcess call sites | [E223.md](explanations/E223.md) |
| E224 | import | error | unreadable import | [E224.md](explanations/E224.md) |
| E225 | import | error | import dedup table full | [E225.md](explanations/E225.md) |
| E226 | import | error | import path table full | [E226.md](explanations/E226.md) |
| E227 | import | error | import too large for SRC buffer | [E227.md](explanations/E227.md) |
| E228 | import | error | import copy truncated | [E228.md](explanations/E228.md) |
| E229 | lexer | error | source exceeds lexer byte buffer, or token table full (fail-closed) | [E229.md](explanations/E229.md) |
| E230 | type-checker/epistemic | error | independence-assuming operation over correlated uncertainty | — |
| E232 | type-checker/struct | error | the same array local initialises two fields | — |
| E236 | type-checker/epistemic | error | binary operation on Knowledge values reuses a correlated binding; independence is not assumed (add `with Correlated`) | — |
| E244 | type-checker/epistemic | error | Knowledge provenance boundary mismatch: the argument's provenance cannot satisfy the parameter's requirement (trusted classes: Source, Literature, Measured) | — |
| E245 | type-checker/epistemic | error | arithmetic between two Knowledge<T> values is not supported | — |
| E246 | type-checker/effects | error | unknown effect, or effect dropped as a ninth slot | — |
| E247 | type-checker/zero-divisor | error | ZD locus is not a well-formed sedenion pair | [E247.md](explanations/E247.md) |
| E248 | type-checker/numeric | error | f128/f256 value conversion is not implemented | [E248.md](explanations/E248.md) |
| E249 | parser/type-checker | error | f128/f256 is reserved for compiler-owned format identity | [E249.md](explanations/E249.md) |
| E250 | type-checker/extern | error | call to an extern C function the native backend does not implement | [E250.md](explanations/E250.md) |
| E251 | type-checker/epistemic | error | product variance shortcut is unsound beyond the octonions (norm not multiplicative on Sedenion/Clifford) | [E251.md](explanations/E251.md) |
| E252 | type-checker/algebra | error | algebra declares a reassociation strategy its multiplication law cannot certify | [E252.md](explanations/E252.md) |
| E253 | type-checker/gpu | error | kernel function must return unit type | — |
| E254 | type-checker/causal | error | is not a node of the declared causal graph | — |
| E255 | type-checker/causal | error | is not d-separated from the other variable given the stated conditioning set | — |
| E256 | type-checker/causal | error | `d_separated` needs a declared causal graph and exactly two variable names, with an optional conditioning set | — |
| E257 | type-checker/causal | error | `indep_dsep`'s argument must be a `d_separated(...)` call the compiler itself discharged, not a hand-written value | — |
| E258 | parser | error | string literal(s) exceed Name capacity (384 bytes incl. quotes); refuses rather than silently truncating | [E258.md](explanations/E258.md) |
| E259 | type-checker/visibility | error | struct field is private in its defining module | — |
| E260 | lexer (lean_single) | error | compound assignment (`+=` `-=` `*=` `/=` `%=` `&=` `\|=` `^=` `<<=` `>>=`) is not supported by lean_single; write `x = x op (e)` | — |
| E261 | type-checker/ontology | error | ontology classes are disjoint and cannot be combined by this operator (e.g. an amount of H2 added to an amount of CO2) | — |
| E262 | type-checker/ontology | error | ontology classes are unrelated: no subsumption between them, so the operator cannot say what the result is an amount of | — |
| E263 | type-checker/modules | error | qualified call is ambiguous: the qualifier names a `use`d module but also collides with an unrelated struct/enum method of the same name, and the compiler cannot yet guarantee which one runs | — |
| E264 | type-checker/enums | error | enum variant payload field of this type is not supported by this compiler (since KL-20 the refusal covers only a field the one-word cell slot cannot hold: a tuple, f128/f256 or Knowledge<T>; docs/compiler/ENUM_PAYLOAD_LAYOUT.md) | — |
| E265 | type-checker/epistemic | error | Temporal validity window mismatch: the provided value's validity window cannot satisfy the required type's validity constraint | [E265.md](explanations/E265.md) |
| E266 | type-checker/modules | error | qualified call resolves to no definition: the qualifier is unresolved or the target function is undefined (formerly warning W044; the call compiled to a body-less stub that trapped at run time, #1568) | — |
| E267 | type-checker/ownership | error | cannot assign through a shared reference: the place is reached through `&T` (explicit `*p` or the auto-deref of `p.f` / `p[i]`), which is read-only; take `&!T` (#888) | — |
| E268 | type-checker/ownership | error | affine value used more than once (an `affine struct` value may be used at most once; unlike linear it need not be used) | — |
| E269 | type-checker/epistemic | error | a `where` refinement on `Knowledge<T>` is not enforced by this compiler yet; the program is refused instead of running with the predicate silently ignored (#2753) | — |
| E270 | type-checker/casts | error | `as string` does not convert a number, bool or char to text; the cast is refused instead of compiling to a program that uses the value as a string pointer (#2354) | — |
| E271 | lexer (Madaros) | error | Unexpected character (byte N): a byte that starts no token is refused at its line and column instead of being kept as an `Error` token; `ε` and `⊥` stay tolerated because the `Knowledge<…>` parameter and call-label parsers consume them by name | — |
| E272 | lexer (Madaros) | error | unterminated block comment: a `/*` (block comments nest) reaches end of file with its depth above zero; reported at the opening `/*` instead of silently swallowing the rest of the file | — |
| E273 | lexer (Madaros) | error | unterminated string literal: a `"` reaches end of file without its closing quote; reported at the opening quote | — |
| E274 | lexer (Madaros) | error | invalid escape sequence in a string literal: only `\n` `\t` `\r` `\0` `\\` `\"` and `\xHH` (two hex digits) are escapes; any other backslash pair used to compile as the bare character | — |
| E275 | type-checker/ownership | error | borrow checker capacity exceeded: a linear or affine binding was not registered | — |
| E276 | lexer (Madaros) | error | integer literal does not fit any 64-bit integer type | ADR-015 row 1. `99999999999999999999` used to wrap to `7766279631452241919` and `0x1FFFFFFFFFFFFFFFF` to `-1`, both with rc=0; now refused at the token's line and column. `-9223372036854775808` (i64 MIN) stays accepted — the minus is a prefix operator, so the literal itself fits — and the `(i64 MAX, u64 MAX]` band stays accepted: 51 bit patterns in the codegen emitters and 6 annotated `u64` literals live there, and choosing within it needs the declared type (the checker's half of row 1) |
| E277 | type-checker/enums | error | enum variant constructor has the wrong number of payload values for its declaration (KL-20) | — |
| E278 | type-checker/enums | error | enum variant pattern has the wrong number of payload sub-patterns for its declaration (KL-20) | — |
| E279 | type-checker/enums | error | an enum whose variants carry payloads is not an integer: `==`/`!=` or an `as` integer cast on it would use its tagged cell's address (KL-20); binding such a value to an integer is an ordinary mismatch | — |
| E280 | type-checker/enums | error | enum match must be exhaustive: some variant is matched by no arm; a guarded arm or a refutable payload sub-pattern does not cover its variant (KL-20) | — |
| E281 | lexer (Madaros, lean_single) | error | unterminated or malformed character literal: a one-character literal with no closing quote, `''`, or a two-character `'ab'` | ADR-015 row 4. `'name` with no closing quote is a lifetime (no token), not a literal; `'é'` is the scalar 233. An unknown escape in a character literal is E274. |
| E282 | lexer (Madaros, lean_single) | error | identifier too long: an identifier holds at most 256 bytes and is refused with its location instead of being split | ADR-015 row 11 (first slice). `id_long300` is refused, `id_long256` is accepted. The 128-byte clamps further down (`parser_name_at`, the export pool) are unchanged. |
| E283 | lexer (Madaros, lean_single) | error | ambiguous operator spelling: `a+-2` (plus a negative, or the uncertainty operator) and `a&!b` (and-not, or a mutable borrow) are refused with a hint to add a space | ADR-015 row 9. `x<-1` is no longer ambiguous: it reads as `x < -1`. `1.0 +- 0.1` and `&!T` after a space, `(`, `,` or `:` are unchanged. |
| E284 | lexer (Madaros, lean_single) | error | digit separator `_` must sit between two digits: `1__0` and `10_` are refused; `1_000` is a number and `500_mg` keeps its unit suffix | ADR-015 row 8. `lean_single` now accepts `_` between digits like Madaros (`1_000_000`, `0xFF_FF`, `1_000.000_5`). |
| E285 | type-checker/units | error | transcendental function argument must be dimensionless | #3549. Normalize by a compatible reference quantity before calling the builtin; `Knowledge<T>` checks the inner type. `sqrt` is unchanged. |
| E286 | type-checker/ontology | error | ontology subsumption could not be verified | [E286.md](explanations/E286.md) |
| E287 | parser/compat | error | Sounio uses `&!T` for exclusive references, not `&mut T` | [E287.md](explanations/E287.md) |
| E288 | diagnostics/ownership | error | use after move (registry constructor) | [E288.md](explanations/E288.md) |
| E289 | lexer (Madaros) | error | malformed binary or octal literal: no digit after `0b`/`0o`, a decimal digit outside the base (`0b102`, `0o8`), or a float suffix (`0b1f32`) | ADR-015 row 5. `0b101`, `0o17`, `0b1010_0101` and `0b1111u8` are accepted; an out-of-range value is E276. |
| E327 | type-checker (Madaros) | error | decimal integer literal does not fit a signed 64-bit type: its true value is a u64 bit pattern and would silently wrap negative as i64 | ADR-015 row 1, the checker's half (SIO-428); agrees with ADR-031 R1. `print_int(9223372036854775809)` used to print -9223372036854775807 with rc=0; now refused in signed positions — a plain i64 parameter, a signed (`i64`/`i32`/`i8`) annotation, or an unannotated `let`/`var` born i64. A `u64` annotation keeps adopting the bit pattern (the six annotated corpus sites); hex/binary/octal spellings stay type-independent bit patterns; decimal 2^63 itself keeps its documented wrapped value; `-9223372036854775808` stays the i64 MIN idiom. lean_single is not checked: its typechecker maps `u64` onto ty_i64, so there is no unsigned target to adopt the band literal. (Numbered E282 when written; renumbered because E282 went to identifier length.) |
| E290 | type-checker/effects | error | unknown effect in handle/perform (SIO-417) | — |
| E291 | type-checker/effects | error | unknown operation for effect (SIO-417) | — |
| E292 | type-checker/effects | error | perform of effect not declared or handled here (SIO-417) | — |
| E293 | type-checker/effects | error | resume outside an on-clause (or in a catch-all clause) (SIO-417) | — |
| E294 | type-checker/effects | error | resume capability used more than once on some path (continuations are linear) (SIO-417) | — |
| E295 | type-checker/effects | error | handle is missing a clause for a performed operation (exhaustivity) (SIO-417) | — |
| E296 | type-checker/effects | error | duplicate clause for operation (SIO-417) | — |
| E297 | type-checker/effects | error | operation argument count mismatch (SIO-417) | — |
| E298 | type-checker/effects | error | perform with live linear bindings (a non-resuming handler would drop them) (SIO-417) | — |
| E299 | type-checker/effects | error | handler backend v1 limit exceeded (results and operation values are i64 words; handler nesting depth at most 8) (SIO-417) | — |
| E300 | type-checker | error | integer constant is out of range for the annotated type: a compile-time-known constant bound to `i8`/`u8`/`i32`/`u32` must fit (SIO-207). `let c: i32 = 2147483648` used to compile and store 2^31 in an `i32`; an `i64` constant expression that overflows (`9223372036854775807 + 1`, `MIN * 2`) is refused with the same code (ADR-031 R1); signed runtime overflow of `+`/`-`/`*`/negation traps instead of wrapping, with `wrapping_add`/`wrapping_sub`/`wrapping_mul` as the explicit wrap | — |
| E301 | type-checker/units | error | unit registry capacity exceeded; refusing to discard a unit dimension | The 128 slots include builtins, named units, and derived dimensions. Reuse existing units or reduce distinct declarations/dimensions; exhaustion never makes a value dimensionless (#3548). |
| E302 | type-checker/control | error | `break` with a value is only allowed inside `loop` | Inside `while` or `for` a `break` carries no value: only `loop` is an expression whose value its breaks supply. Use `loop { .. }`, or assign a `var` declared before the loop and `break` bare. The value used to be lowered and dropped. |
| E303 | native-lowering/epistemic | error | GUM channel capacity exceeded: first-order lowering supports at most 64 channels per function | Also: second-order lowering keeps a Hessian for at most 128 locals per function; a local past that is refused instead of reading back as a structural zero from `hessian_of`. Also: the pure-helper transfer table and the f64-global table hold 512 entries each; a program past that is refused (they used to hold 64 and silently dropped the rest). Includes synthetic residual channels in a compilation using Knowledge or uncertainty operations. Pure numeric bookkeeping alone does not trigger this refusal (#3545). |
| E304 | native-lowering/epistemic | error | GUM correlation channel capacity exceeded: correlate() supports only channels 0 through 63 | Applies to both literal and runtime correlation coefficients; refusing preserves covariance instead of silently assuming independence (#3545). |
| E305 | type-checker/epistemic | error | the consistency policy of meet must be a positive numeric literal | An `E_n` limit is a declared modelling choice (ADR-016, decision 3.3), not a value computed at run time. Write `meet(a, b, consistency: 2.0)`. |
| E306 | type-checker/epistemic | error | retract needs `because:` with a non-empty string literal | Leaving a contest is explicit and its reason is recorded (ADR-016, decision 4.3): `retract(c, x, because: "...")`. |
| E307 | native-lowering/epistemic | error | malformed ADR-016 contest or meet | Retract names a value that is not a source of the contest, a statistic gets fewer than two sources, meet gets one source that is not a contest, or a compilation holds more than 8 sources in a contest or 64 contests. | Refused at compile time instead of ignoring the source or reading the statistic as 0. |
| E308 | type-checker/control | error | the `break` values of this `loop` have different types | A bare `break` is `()`. The first `break` fixes the type of the `loop` expression and every other `break` must match it, as the arms of an `if` must. |
| E309 | native-lowering/globals | error | the initializer of a module-level global can be neither evaluated at compile time nor run before `main` | A constant folds into the image; a closed initializer (literals, struct, array and tuple literals, `None`, `Type::Variant`, and operators over them) runs at `main`'s entry, a fixed array element by element. An initializer that calls a fn or names another global and does not fold is refused: run before `main` outside its module it could bind another module's definition. It used to be dropped and the global read zero. Declare the global without an initializer and assign it in `main`. |
| E310 | type-checker/epistemic | error | printing a Knowledge value would show its nominal value without its uncertainty and confidence | The spec fixes no display form for `Knowledge<T>`: Madaros printed `.value` and lean_single the handle address. Print the field you mean (`k.value`, `k.variance`, `k.confidence`); reading `.value` needs `with Epistemic`. |
| E313 | type-checker/epistemic | error | an f64 operand of Knowledge arithmetic is not a compile-time constant | `Knowledge<f64>` (+ - * /) `f64` treats the f64 side as exact (variance 0, confidence 1, no noise source) only when it is a float literal, its negation, or a module-level `let`/`const` whose initialiser is a float literal (or its negation), whose name no other module-level declaration in any loaded module shares, and which no local shadows. Any other f64 is refused: its type says nothing about its uncertainty, and promoting it would let a measured number pass as exact. State the claim with `Knowledge(s, ...)` or `measure(s, uncertainty: 0.0)`. lean_single promotes every f64. |
| E312 | native-lowering/epistemic | error | `hessian_wrt` source is not a measured source that the value depends on | `hessian_wrt(z, x, y)` indexes second derivatives by the measured sources themselves, not by positional channel indices (the deprecated `hessian_of(z, j, k)`, W047). Refused at compile time when x or y is not a `Knowledge` binding from `measure()` (or `Knowledge(...)`), carries no single channel, or z does not depend on that channel — instead of reading a Hessian slot by a renumbered position. |
| E311 | native-lowering/fields | error | the index of field `f` in `fn` is not read from the receiver's type | Only with `SOUNIO_STRICT_FIELD=1`. Without a typed receiver the lowerer picks a field index by name: a vote across every struct declaring it, or the first byte of the name modulo 64. When the structs disagree the read or store lands on another field. The refusal lists each guessed field and its function; "(uncertainty bookkeeping)" marks a first-order variance site, where the guess would bind or read another field's variance. Give the receiver a type the lowerer can see: a typed local, a call with a declared return struct, or one of the first two struct slots of a tuple. |
| E314 | type-checker/epistemic | error | Knightian uncertainty (ε=⊥) cannot satisfy required confidence or error bound, or a named Knightian source has conflicting bounds | A `Knowledge` value carrying one or more named Knightian uncertainty sources (`knight("name", lo, hi)`) or annotated `ε=⊥` cannot satisfy a precise requirement (`ε < x`, `ε >= x`, `ε = x`), and re-declaring the same Knightian source name with different bounds is rejected at compile time. Pass the value to `Knowledge[T, ε=⊥]` or unannotated `Knowledge<T>`, or use consistent bounds for the same source name. |
| E315 | type-checker/traits | error | type argument does not implement a trait bound of the generic function's type parameter | A generic function declares `fn f<T: Tr>(..)` and a call instantiates it with a type that has no `impl Tr for Type` (`f::<X>(..)` with no `impl Tr for X`). The bound is checked at the call; a type parameter of the caller satisfies it when it declares the same bound (`fn g<U: Tr>(u: U) { f::<U>(u) }`). Add the impl, or call with a type that has one. |
| E316 | type-checker/traits | error | no trait bound of this type parameter declares the method | In a generic function, a method called on a value of type parameter `T` must be declared by one of `T`'s bounds (`fn f<T: A>(x: T) { x.m() }` needs `m` in trait `A`). An unbounded type parameter declares no methods. Add the bound that declares the method, or call it on a concrete type. |
| E317 | type-checker/generics | error | a type parameter of this generic struct literal is determined by no field and no turbofish | `struct Pair<A, B> { d: f64 }` has parameters that no field uses (a phantom or marker parameter). A literal `Pair { d: 3.0 }` cannot say which `Pair` it builds, and the checker used to name it `Pair__T__T`, which no declaration matches. Write the arguments on the literal: `Pair::<Na, Cl> { d: 3.0 }`. |
| E318 | type-checker/generics | error | the turbofish of this struct literal has the wrong number of type arguments, or names a type its fields contradict | `Pair::<Na> { .. }` for a two-parameter struct, or `Box2::<f64> { v: 1 }` when the field fixes the parameter to another type. Give one argument per declared parameter, matching what the fields already determine. |
| E319 | type-checker/traits | error | two impls of the same method on different instances of one generic struct would share one symbol | `impl Lj for Pair<Na, Cl>` and `impl Lj for Pair<Sr, Na>` both define `lj`, and the IR names an impl method after the base struct (`Pair_lj`), so the later body would answer for both instances. The compiler refuses the second impl until symbols are per instance. |
| E320 | type-checker/traits | error | impl target names no declared type | `impl Ghost { .. }` or `impl Tr for Ghost { .. }` where no struct, enum, primitive or type parameter called `Ghost` exists. It used to be accepted, and a call that reached its methods trapped at run time. Declare the type, or fix the name. |
| E321 | type-checker/effects | error | a conformity decision cannot discard the measurement budget | `fn judge(k: Knowledge<f64>) -> bool with Decide, Epistemic { k.value < 5.0 }`, or `acknowledge(k, ..)` / `require_confidence(k, ..)` called inside a `with Decide` body. A decision must keep the uncertainty until the judgement: keep `k` as `Knowledge` and decide on the budget. Outside a decision the discard still type-checks with its visible `Epistemic` effect. |
| E322 | type-checker/ontology | error | the item is not admissible for this decision | `decide k for Specimen as Target within [lo, hi] under simple` where the declared ontology does not entail `Specimen ⊑ Target`. The admissibility of the item is part of the judgement and is checked at compile time; declare the subclass relation or decide for an admissible class. |
| E323 | type-checker/effects | error | the decision kernel is reachable only through a decide block | A hand-written call to `__sounio_decide`, or a function of that name defined outside `metrology::judgement`. Either would reach the decision kernel around the admissibility check. Write a `decide` block instead. |
| E324 | type-checker/ontology | error | admissibility cannot be certified for this ontology | `decide k for A as B ...` where `A ⊑ owl:Nothing` in the ontology (an unsatisfiable class entails every class), where the ontology is inconsistent, where a declared role is inverse, functional or symmetric (outside OWL 2 EL), where a property chain breaks the OWL 2 EL range restriction, where the ontologies exceed the classifier's capacity, or where the derivation does not fit the 48-line certificate (S2b). Entailment by vacuity is refused rather than accepted; the note line names which case applies. |
| E325 | type-checker/units | error | unknown unit in f64<UnitExpr> annotation or numeric literal suffix: the name is not a builtin or declared unit | A unit name that is neither registered nor a lazily registered builtin (`J`, `eV`, `keV`, `MeV`, `GeV`) is refused instead of silently becoming dimensionless. `lean_single` prints the same text without a code. |
| E326 | type-checker/functions | error | duplicate parameter name | Give each named parameter in a function a distinct name. |
| E328 | type-checker/sessions | error | channel type requires a declared session protocol | Use a declared session protocol in the channel type. |
| E329 | type-checker/arrays | error | array repeat count must be a compile-time integer literal | Write an integer literal as the count in the array repeat expression. |
| E330 | type-checker/generics | error | a generic instance has no injective name | The instance name of a generic struct, `_Mg` followed by the length-prefixed template name and arguments, would pass 380 bytes, or a type argument has a form with no instance spelling (a fn type, `Knowledge<T>` and similar). A truncated name, or one shared spelling for several argument types, would make two instances one type, so the instance is refused. Shorten the type names, or wrap the argument in a named struct. |
| E331 | parser/items | error | a type name beginning with `_M` is reserved for generic instance names | Struct, enum and type-alias names beginning with `_M` are refused: generic instance names begin with `_M`, and a user type of the same spelling would be that instance. Rename the type. |
| E332 | type-checker/epistemic | error | correlation coefficient rho must be in [-1.0, 1.0] | `correlate(a, b, rho)` refuses any correlation coefficient outside `[-1.0, 1.0]` or `NaN` (at check time for literals including negative/integer spellings, and fail-closed at runtime for dynamic values). |
| E333 | type-checker/epistemic | error | correlate(a, b, rho) requires two distinct bindings; self-correlation is identically 1.0 | Self-correlation is identically `1.0` and cannot be overridden via `correlate(x, x, rho)`. |
| E335 | type-checker/epistemic | error | a Knightian source declares no identity | `knight(name, lo, hi)` without `identity:` is refused (ADR-032 Amendment A1.4): there is no default. Write `knight(name, lo, hi, identity: quantity)` for one unknown shared by name across calls and modules (a model parameter or named constant of unknown value), or `knight(name, lo, hi, identity: occurrence(author("label")))` for one unknown per observation. A value that is neither is also refused here. |
| E337 | type-checker/epistemic | error | `occurrence()` takes an `author("label")` key: a literal, a variable or any other expression is not an observation key | `identity: occurrence(k)` accepts only an `author("label")` string literal today (ADR-032 Amendment A1.4). A literal such as `occurrence(42)`, a variable, or any other expression is refused: the reader's `ObsKey` from `row.key` does not exist yet (ADR-036 S2). An `author` key is labelled in the type and never cancels with another occurrence, not even one with the same label. |
| E338 | type-checker/sedenion | error | sedenion adaptation requires four literal 16-bit masks with disjoint positive and negative bits for each operand | Direct calls to `sedenion_adapt_step_i64` require four literal signed 16-bit masks `(zp, zn, wp, wn)` where positive and negative bits do not overlap within either operand. |
| E339 | type-checker/sedenion | error | internal certified sedenion entry point is reserved to algebra/sedenion_adaptation | `__sounio_sedenion_apply_certified_i64` is internal to `algebra/sedenion_adaptation` and cannot be called, referenced, or redefined outside it. |
| E340 | type-checker/sedenion | error | sedenion recurrence requires literal 16-bit reflection and disjoint signed update masks | Direct calls to `sedenion_recurrence_step_i64` require a literal 16-bit reflection mask and literal disjoint positive/negative signed update masks. |
| E341 | type-checker/sedenion | error | sedenion recurrence transition mixes base readout | The sedenion recurrence transition matrix fails `L * D = D_readout * L`, mixing channels into the `e3 + e10` base readout. |
| E342 | type-checker/sedenion | error | sedenion recurrence adaptation leaks into base readout | The sedenion recurrence update masks fail `L(w) = 0`, allowing adaptation updates to leak into the base readout. |
| E343 | type-checker/sedenion | error | sedenion SO(4) recurrence requires two disjoint literal kernel planes and supported literal angles | Sedenion SO(4) and ergodic recurrence calls require literal disjoint kernel-plane encodings and supported literal rotation angles. |
| E344 | type-checker/sedenion | error | sedenion SO(4) rotation mixes channels in the base readout | At least one SO(4) plane axis falls outside `ker((e3 + e10) * -)`, mixing channels into the base readout. |
| E345 | type-checker/sedenion | error | NATR-SSM requires literal sedenion basis triad (ta, tb, tc) in 0..15 with nonzero associator | Direct calls to `natr_step_forward_i64` require literal basis indices `ta, tb, tc` in `0..15` with nonzero associator `[e_ta, e_tb, e_tc] != 0`. |
| E346 | type-checker/sedenion | error | NATR-SSM requires six literal 16-bit masks (zp, zn, vp, vn, dp, dn) with disjoint +/- bits and orthogonal popcount-2 (v, d) plane | Direct calls to `natr_step_forward_i64` require six valid literal masks with disjoint +/- bits, orthogonal popcount-2 `(v, d)` plane, and zero dark-forgetting leak `z * d == 0`. |
| E347 | type-checker/sedenion | error | internal certified NATR entry point is reserved to ssm/natr_sedenion | `__sounio_natr_step_certified_i64` is internal to `ssm/natr_sedenion` and cannot be called, referenced, or redefined outside it. |
| E348 | type-checker/sedenion | error | sedenion annihilation failed | The four literal masks in `sedenion_adapt_step_i64` fail the algebraic annihilation check `z * w == 0` required to isolate readout from adaptation. |
| E349 | type-checker/sedenion | error | non-ergodic SO(4) macro-schedule leaves stationary drift subspace | A two-phase SO(4) ergodic macro-schedule has `det_scaled <= 0`, leaving a `+1` stationary drift eigenspace. |
| E350 | type-checker/epistemic | error | truncating a value that carries a source is refused without a declared method | ADR-032 decision 22. Integer division and remainder, a cast of a float to an integer, and floor/ceil/trunc/round of a value derived from an uncertain quantity are refused: first-order propagation would report variance 0, a false zero. Declare the method with `with_method(x, method: interval)` (or `monte_carlo`), or discard the sources with `drop_uncertainty(x, reason: "...")`. A value whose sources are Unknown (a Knowledge parameter, an opaque call) is not refused: it compiles to a run-time check that fails closed if the value carries uncertainty. |
| E351 | type-checker/epistemic | error | drop_uncertainty needs a reason | `drop_uncertainty(x, reason: "...")` takes a non-empty string literal. The compile prints a `certificate: discard` line with the site, the sources discarded and the reason. The result is a typed trace, never a source and never Zd: truncation after it is accepted, `require` accepts it, `require_exact` refuses it (E352). |
| E352 | type-checker/epistemic | error | require_exact refuses a value with a source, Unknown sources or a discard | ADR-032 decision 22. A discarded value passes `require` but is not exact. |
| E353 | type-checker/epistemic | error | with_method needs a declared method | `with_method(x, method: interval)` or `method: monte_carlo`. |
| E354 | type-checker/sedenion | error | Box-Kite CMS tiers require disjoint kernel axes and elliptic SL(2,Z) parameters | The tier axes `(a1, b1, a2, b2)` must partition the 4D kernel `ker((e3+e10) * -)` into disjoint pairs with elliptic SL(2, Z) coupling `1 <= k*m <= 3` in each tier. |
| E355 | type-checker/reversible | error | Landauer destructive assignment inside reversible fn: use +=, -=, ^=, or swap(&!a, &!b) | Inside a `reversible fn`, plain `=`, `*=`, `/=`, `%=` and non-reversible mutating calls erase information and violate bijectivity. Use reversible updates `+=`, `-=`, `^=`, `swap(&!a, &!b)`, or `reversible fn` calls. |
| E356 | type-checker/reversible | error | self-aliasing or unproven array/place footprint overlap in reversible update | In a reversible update `p += g` / `swap(&!a, &!b)`, the write footprint overlaps the read footprint (or uses non-disjoint array indices), preventing exact inversion. Use provably disjoint constant or affine indices (e.g. `s[4]` vs `s[6]`, `s[2*i]` vs `s[2*i + 1]`). |
| E357 | type-checker/reversible | error | reversible branch or loop join violates predicate preservation without valid ensure postcondition | Keep predicate inputs unchanged and repeat the same predicate in an optional `ensure`. Preserve loop bounds and avoid early exits. |
| E358 | type-checker/reversible | error | lossy target or non-reversible adjoint in reversible computation | Reversible `+=`/`-=`/`^=` updates are permitted only on exact Abelian integer targets (`i64`, `i128`, `u64`, etc.); `f64`/`f32` targets must use bit-preserving `swap(&!a, &!b)`. FMA-contracted calls in reversible RHS and `invert` / `counterfactual` on a non-`reversible fn` are also refused. |
| E359 | type-checker/reversible | error | live rollback_revivable on an irrevocably sealed Revivable<T> state outside counterfactual | Calling live `rollback_revivable` on a `Revivable<T>` biological state after `seal_irrevocable` has latched is forbidden; use `counterfactual { ... }` to rewind in silico in `O(1)` memory. |
| E361 | type-checker/epistemic | error | post-selection unconditioned fusion: fuse_joint/fuse_seq requires centered errors and justified covariance under the selection event | A selected value retains its provenance through `contrast_orthogonal` and `drop_selection`. An independent observation avoids the original selection event. |
| E362 | type-checker/epistemic | error | drop_selection cannot sever shared calibrator or batch source overlap | ADR-040 (`α`): `drop_selection(target, screened_by)` is refused when `target` and `screened_by` share any aleatory/batch/calibrator source in `ns_table`. |
| E363 | type-checker/epistemic | error | nonlinear or opaque selection predicate cannot discharge polyhedral conditioning | ADR-040 (`α`): `selective_fuse_polyhedral` requires an affine polyhedral selection event (`a^T y <= b`); nonlinear products of sourced values or opaque predicate calls are refused. |
| E364 | type-checker/epistemic | error | sequential scalar fusion reduction omits global BLUE weights outside column space | ADR-040 (`α × γ`): `certify_blue_sufficient` refuses correlated nested `fuse_seq` summaries whose column space excludes the global GLS BLUE weights; use `fuse_joint*`. |
| E365 | type-checker/epistemic | error | post-selection fusion under symmetric ancillary contrast requires conditional covariance justification (error centeredness survived) | ADR-040 (`α`): Under a sign-symmetric location-ancillary selection event (e.g. `x1 == x2` or `abs(x1 - x2) <= tol`), error centeredness `E[eps \| E] = 0` survives while conditional covariance shifts (e.g. `0 -> +1`); call `justify_conditional_covariance(obs, cov_cond)` before `fuse_joint*`/`fuse_seq`. |
| E371 | type-checker/epistemic | error | fixed-horizon epistemic confidence crosses adaptive stopping boundary | ADR-040 (`δ`): `fixed_horizon_ci` is refused when the estimator's sources overlap an adaptive `while`/`break` stopping boundary; use `anytime_ville_cs`. |
| E372 | type-checker/epistemic | error | confounded observational estimate used as causal intervention outside counterfactual | ADR-040 (`ε`): `intervene_do` refuses an `observe_confounded` value outside `counterfactual`; abduce latent confounders via `abduct_intervene`. |
| E373 | type-checker/epistemic | error | non-modular structural abduction shares confounder with intervened policy | ADR-040 (`ε`): `abduct_intervene(st, policy, mech)` requires `ns_disjoint(policy, mech)` so the counterfactual policy severs all downstream mechanism confounders. |
| E374 | type-checker/epistemic | error | trajectory fusion strips correlated numerical discretization epistemic source | ADR-040 (`ζ`): `fuse_trajectory_iid` refuses values tagged with `numerical_source`; use `fuse_trajectory_numerical` to preserve the `+1`-correlated discretization variance floor. |
| E375 | type-checker/epistemic | error | collider-induced moral coupling violates conditional independence or causal modularity | ADR-041 (`η`): chained or escaped collider predicates (e.g. `u1 + u2 == 0` and `u2 + u3 == 0`) couple ancestrally disjoint variables through transitive moral cliques even if mediator `u2` is dropped on return; stratify the mediator via `stratify_mediator` or `stratify_ontology_evsi`. |
| E376 | type-checker/epistemic | error | nonlinear operator applied to collapsed group heterogeneity without Jensen curvature transport | ADR-041 (`θ`): evaluating a nonlinear function (e.g. `nonlinear_reciprocal_exposure`) on an aggregated `mean_across_groups` parameter ignores Jensen divergence; evaluate at unit level via `map_groups_nonlinear_inv` or certify curvature bounds with `jensen_transport`. |
| E377 | type-checker/epistemic | error | individual safety decision uses collapsed population-mean estimand or unstratified Gaussian tail | ADR-041 (`θ`): individual safety judgments refuse collapsed population-mean estimands (ecological fallacy) and unstratified biological heterogeneity under Gaussian quantiles; use `decide_cantelli_safety` or stratify phenotypes via `stratify_ontology_evsi`. |
| E378 | type-checker/epistemic | error | post-fold reference to sealed group-level source loses cross-observation covariance | ADR-041 (`θ` / `N-26`): once `seal_fold_group` collapses a `.groupLevel g` source, any later unsealed observation referencing the same `group_id` is refused to prevent silent covariance loss (`cov_fold_singleton`). |
| E379 | type-checker/reversible | error | fixed-point scale mismatch or unwitnessed qlift_rn quantization deadzone in reversible forensic lane | Match fractional widths in `q_inject_scaled`. Attaching an integer transcript cannot discharge a tracked damped state at `certify_forensic_unique`. |
| E381 | type-checker/reversible | error | non-reversible primal or dynamic activation tape inside O(1) reversible adjoint | ADR-042 (`κ` / `SC_rev`): `adjoint_o1_clarke_step` and `adjoint_o1_raw_ste` require a `reversible fn` primal kernel with zero dynamic activation tape (`tape_allocated_primal` refused) so cotangents run in `O(1)` memory. |
| E382 | type-checker/reversible | error | uncertified straight-through gradient or zero-straddling Clarke quantization tube in descent/window certification | Descent and TDM require known ordered Clarke bounds excluding zero. Raw STE is refused. |
| E383 | type-checker/epistemic | error | linear RefusedObligation dropped silently or bypassed via uncertified fallback dose | ADR-042 (`λ` / `ADR-025`): every `RefusedObligation` (`refuse_*`) must be linearly consumed via a constructive `prescribe_*` eliminator or returned; wildcard discards, overwrites, and `unwrap_or_default_dose` fallbacks are refused. |
| E384 | type-checker/epistemic | error | prescription mechanism mismatch for RefusedObligation or futile post-seal assay turnaround | Use a matching mechanism and a known clock at or after the refusal, with a nonnegative delay and arrival strictly before the original seal. |
| E385 | type-checker/reversible | error | non-injective syndrome packing, missing second moment, or i64 syndrome overflow risk in O(1) forensic decode | Check the declared packing span and moment bound. Two moments permit a candidate only. A residual supplied by the caller cannot prove replay. |
| E386 | type-checker/reversible | error | non-reversible kernel or stripped ULP quantization radius in bidirectional affine contractor | ADR-043 (`ξ` / `SC_rev`): `contract_affine_fwd`, `contract_affine_bwd`, and `falsify_bidirectional_meet` require a `reversible fn` kernel and intact ULP quantization remainder (`drop_ulp_radius` refused) to avoid false falsification. |
| E387 | type-checker/epistemic | error | unmeasured dark compartment unwrapped as point value or extracted without strip contraction and meet certification | ADR-043 (`ξ` / `β`): latent compartment zonotopes (`latent_affine_prior`) cannot be point-unwrapped (`unwrap_dark_point_unchecked` refused) or extracted without strip contraction (`contract_strip_obs_at_clock`) and non-empty meet certification (`certify_nonempty_meet`). |
| E388 | type-checker/epistemic | error | preferential sampling bias from endogenous observation clock on persistent process without Doob martingale innovation | ADR-043 (`ν` / `EPI43`): `sample_persistent_at` under an endogenous epistemic clock (`filt_ns != 0` overlapping `persist_ns`) shifts full-cohort mean and covariance (`+1/2`); project via `project_doob_innovation` or use orthogonal `fresh_assay_innovation_at`. |
| E389 | type-checker/epistemic | error | prescription turnaround checked against mean percolation time instead of certified lower seal envelope | ADR-043 (`ο` / `E359`): `prescribe_before_endogenous_seal` refuses `mean_only_seal_horizon` and any turnaround `t_now + dt_assay >= env.lo_day` violating the contracted autocatalytic lower seal horizon. |
| E391 | type-checker/spatial | error | requested initiation interval is infeasible due to loop-carried operator latency recurrence | ADR-044 (`@pipeline` / `RecMII`): a loop-carried dependence chain has recurrence bound `RecMII = ceil(latency / distance)` exceeding `@pipeline(ii = K)` at the declared `@clock(mhz = ...)`; eliminate float recurrence with carry-deferred `KulischF32Acc` (`RecMII = 1`) or relax `ii`. |
| E392 | type-checker/spatial | error | requested initiation interval is infeasible due to memory bank port contention | ADR-044 (`@pipeline` / `@memory_ports` / `ResMII`): unpartitioned array reads/writes per iteration (scaled by `@unroll`) exceed available bank ports, forcing `ResMII = ceil(accesses / ports) > ii`; partition into register arrays (`len <= 16`) or raise `@memory_ports` / `ii`. |
| E393 | type-checker/spatial | error | @reproducible reduction contains tree-dependent or cyclic-interleaved floating-point accumulation | ADR-044 (`@reproducible` / `@exact_rounded`): direct `f32`/`f64` loop-carried or modulo-interleaved (`partial[i % K] += ...`) summation diverges across CPU, GPU warp trees, and FPGA unrolling under non-associative IEEE rounding; use associative carry-deferred `KulischF32Acc`. |
| E394 | type-checker/spatial | error | @exact_rounded reduction performs mid-loop double rounding or lossy compensated arithmetic | ADR-044 (`@exact_rounded`): single-rounding exactness refuses calling `kulisch_f32_to_bits_rn` inside loops, finalizing the same accumulator multiple times, or lowering through lossy float/compensated shortcuts (`kahan_f32_add`, `twosum_f32`, or `f32`/`f64` casts). |
| E395 | type-checker/algebra | error | declared commutativity or associativity law is refuted by the algebra structure-constant table | ADR-045: the declared `mul: commutative` or `mul: associative` claim is contradicted by the `cayley_dickson` level or `rule(i, j, coeff, k)` table (`C[i,j] != C[j,i]` or `[e_i,e_j,e_k] != 0`). |
| E396 | type-checker/algebra | error | declared alternativity law is refuted by polarized trilinear associators on the structure-constant table | ADR-045: in Sedenions (`S16`), basis squares satisfy `[e_i,e_i,e_k]=0` (`0/256` failures) yet `672` triples break polarized alternativity `[e_i,e_j,e_k]+[e_j,e_i,e_k]=0`, violating `(x*x)*y=x*(x*y)` for `x=e_1+e_10, y=e_4`. |
| E397 | type-checker/algebra | error | declared flexibility or certified_selective reassociation lacks certified flexible structure constants | ADR-045: `mul: flexible` requires `[e_i,e_j,e_k]+[e_k,e_j,e_i]=0` across all basis triples, and `reassociate: certified_selective` requires a valid `cayley_dickson` or `rule(...)` structure-constant table. |
| E398 | type-checker/algebra | error | unconditional floating-point zero-divisor collapse to 0.0 is unsound under IEEE-754 NaN and Inf propagation | ADR-045: on algebras with zero divisors over `f32`/`f64`, rewriting zero-divisor pairs `(u*v)` to `0.0` unconditionally erases `NaN` and `Inf - Inf`; require `zd_collapse: finite_guarded` or an exact integer carrier. |
| E399 | type-checker/effects | error | handler clause for '@resumes(once)' operation may abandon continuation without resuming | ADR-046: two-channel `(norm, exit)` continuation multiplicity inference found `lo = 0` on some path (branch without `else`, early `return`, or catch-all `on _`), violating `@resumes(once)` `[1..1]`. |
| E400 | type-checker/effects | error | handler clause for '@resumes(never)' operation cannot invoke 'resume' | ADR-046: `@resumes(never)` enforces `[0..0]` abort-only handling so linear callers need not conserve across resumption. |
| E401 | type-checker/effects | error | cannot suspend live linear resource across non-once effect operation | ADR-046: strict `linear` resources require guaranteed `[1..1]` resumption (`@resumes(once)` or an enclosing handler whose clause infers `[1..1]`) across `perform`; consume before suspending or use `affine struct`. |
| E402 | type-checker/effects | error | cannot call function with non-once algebraic effect while holding a live linear resource | ADR-046: interprocedural call into a function declaring user effect `Eff` may suspend on an operation lacking `[1..1]` guarantee while a strict `linear` resource is live in the caller. |
| E403 | type-checker/epistemic | error | @finite_epistemic threshold guard uses fail-open floating-point comparison that accepts NaN | ADR-047: under IEEE-754, unordered `NaN > bound` evaluates to `false`, so `if unc > bound { reject }` silently accepts `NaN` uncertainty/variance; use positive finite-guarded acceptance (`epistemic_accept_within_f64_bits`). |
| E404 | type-checker/epistemic | error | @finite_epistemic uncertainty or variance is negative or statically non-finite | ADR-047: epistemic uncertainty/variance must be finite and non-negative; negative literals or `0.0/0.0` / `1.0/0.0` literals violate the finite-rational soundness invariant. |
| E405 | type-checker/algebra | error | declared norm: multiplicative law is refuted by zero-divisor or non-alternative structure constants | ADR-047: Hurwitz–Degen norm multiplicativity `‖x·y‖² = ‖x‖²·‖y‖²` holds constructively iff Cayley–Dickson level `< 4` and zero divisors are absent; refuted on sedenions `S16` (`(e1+e10)*(e4-e15) = 0`). |
| E406 | type-checker/algebra | error | declared reassociate: moufang_certified lacks certified polarized-alternative structure constants | ADR-047: Moufang middle rewrites and Degen norm factorization require certified polarized-alternative structure constants (`cd_level < 4` or zero polarized alternativity failures). |
| E407 | type-checker/fault-tolerance | error | @fault_tolerant(tmr) claims immunity outside datapath domain (full or voter unmasked envelope) | ADR-047: majority TMR masks datapath bit upsets (`domain = datapath`) but cannot mask single-point upsets in the final voter or control transfer; narrow contract to `domain = datapath`. |
| E408 | type-checker/fault-tolerance | error | @fault_tolerant(tmr, domain = datapath) lacks three independent barriered lanes or distinct voter inputs | ADR-047: datapath TMR requires explicit `tmr_lane_barrier` markers on all three lanes `{0, 1, 2}` and a `tmr_vote_*` call with syntactically distinct operands so replicas cannot collapse. |
| E409 | type-checker/epistemic | error | @finite_epistemic expression multiplies an unguarded value by zero | ADR-048: under IEEE-754 Binary64, `(+/-Inf) * 0.0 = qNaN`; guard operand finiteness with `epistemic_is_finite_nonneg_f64_bits` or `is_finite` before `* 0.0`. |
| E410 | type-checker/epistemic | error | @finite_epistemic expression subtracts an unguarded value from itself (`x - x`) | ADR-048: under IEEE-754 Binary64, `Inf - Inf = qNaN` and `NaN - NaN = qNaN`; guard operand finiteness with `epistemic_is_finite_nonneg_f64_bits` or `is_finite` before `x - x`. |
| E411 | type-checker/spatial | error | @exact_dot kernel contains intermediate floating-point rounding or truncated single-value accumulator | ADR-048: `@exact_dot` requires unrounded `KulischF64DotAcc` (`kulisch_f64_dot_add_bits`) 144-limb exact accumulation rather than `f64` multiply-add, FMA, Kahan, or 72-limb `kulisch_f64_add_bits`. |
| E412 | type-checker/spatial | error | @exact_dot rounds or casts before outer dot-product reduction completes | ADR-048: `@exact_dot` permits only a single post-loop `kulisch_f64_dot_to_bits_rn` projection and forbids casts/roundings inside loops. |
| E413 | type-checker/fault-tolerance | error | @fault_tolerant(tmr, syndrome = audited) lacks syndrome/status emission on three independent lanes | ADR-048: `syndrome = audited` requires calling `tmr_syndrome_i64` or `tmr_status_i64` with three syntactically distinct lane bindings. |
| E414 | type-checker/fault-tolerance | error | @fault_tolerant(tmr, syndrome = audited) discards audit output or claims impossible double-fault correction | ADR-048: 3-lane majority TMR detects distinct multi-lane faults (`status = 2`) for fail-closed handling but cannot correct colliding/double faults (`correct_double`) or drop `tmr_syndrome_i64`/`tmr_status_i64` results. |
| E415 | type-checker/epistemic-silicon | error | @epistemic_silicon kernel lacks 3 barriered Kulisch136 lanes or uses legacy divider/rounded accumulation | ADR-049: `@epistemic_silicon` requires three anti-collapse `kulisch136_lane_step(0/1/2, ...)` radix-2^32 lanes feeding `kulisch136_tmr_vote_syndrome` over distinct lane accumulators without intermediate float rounding or legacy `/ 30` limbs. |
| E416 | type-checker/epistemic-silicon | error | @epistemic_silicon discards vote syndrome or erases SEU provenance into clean zero-uncertainty Knowledge | ADR-049: hardware SEU recovery (`status = 1`) preserves exact numerical value while changing epistemic provenance; discarding `kulisch136_tmr_vote_syndrome` / `.syndrome` or calling `silicon_erase_syndrome_unchecked` / `measure(..., uncertainty: 0.0)` without `status == 0` guard is forbidden. |
| E417 | type-checker/epistemic-silicon | error | @epistemic_silicon extracts Knowledge<f64> or voted_bits without fail-closed status == 2 split-brain guard | ADR-049: distinct multi-lane corruption across 136 limbs (`status = 2`) has no trusted majority; callers must lift through `silicon_lift_knowledge_f64` or branch explicitly on `status == 2` / `vote.status != 2`. |
| E418 | type-checker/reversible | error | kulisch136_unadd_bits called on lossy floating-point carrier or after terminal RNE seal | ADR-049: O(1) exact counterfactual unaccumulation requires an unrounded abelian `Kulisch136Acc` before `kulisch136_to_bits_rn` rounds/seals that accumulator. |
| E419 | type-checker/reversible | error | kulisch136_unadd_bits called without kulisch136_operands_finite_bits guard or clears non-finite taint | ADR-049: reversing `(+/-Inf) * b` or `NaN` in an additive group requires guarding finite inputs with `kulisch136_operands_finite_bits` and never resetting `acc.nan_flag = 0`. |
| E420 | compiler/verification | error | --emit-lean-cert requested for kernel lacking verified spatial/epistemic/TMR contract | ADR-049: zero-axiom Lean 4 translation certificates (`--emit-lean-cert`) require a checked `@epistemic_silicon`, `@exact_dot`, or `@fault_tolerant` kernel contract. |
| E422 | type-checker/persistent | error | @persistent requires &![i64; N] with literal N in 1..16 | Use a first parameter of type `&![i64; N]` with a literal length from 1 through 16. |
| E423 | type-checker/persistent | error | @persistent requires disjoint indexed storage and unit return | Return unit, keep mutable arrays disjoint and use provably bounded indices. |
| E424 | type-checker/persistent | error | @persistent requires Mut and a closed body without calls or capture | Declare Mut. Keep the body free of calls, recursion, inversion and task capture. |
| E425 | compiler/persistent | error | only one @persistent or @storage service per compilation | Select one persistent or storage top per compilation and remove incompatible scheduling or replication. |
| E426 | compiler/persistent | error | @persistent or @storage target or certificate unavailable, use native or U250 without --emit-lean-cert | Use a local top with native or U250 emission and omit `--emit-lean-cert`. See [persistent services](../guide/persistent-services.md) for the parser's E421 placement rules. |
| E441 | type-checker/epistemic-silicon | error | unconditioned hardware-syndrome vote or SiliconKnowledgeF64 passed into fusion or clinical verdict | ADR-053 (`α + Silício`): hardware-syndrome-bearing `EpistemicSiliconVote` / `SiliconKnowledgeF64` operands must pass through `condition_on_hardware_syndrome` or `fuse_syndrome_conditioned` before `fuse_joint*`, `fuse_seq`, or `pbpk_clinical_verdict`. |
| E442 | type-checker/epistemic-silicon | error | selective hardware censoring filters CorrectedSEU runs by status == 0 before fusion without conditioning selection | ADR-053 (`α`): filtering a cohort by `status == 0` / discarding `CorrectedSEU` (`status == 1`) runs biases centered error mean (`0 -> -1/3`); preserve and condition the physical selection event rather than censoring. |
| E443 | type-checker/epistemic-silicon | error | SplitBrain (status == 2) value or raw_bits extracted without fail-closed RefusedHardwareSplitBrain guard | ADR-053 (`Silício`): reading `.value` or `.raw_bits` on a `SiliconKnowledgeF64` without `unwrap_silicon_safe` or an explicit fail-closed `status == 2` -> `RefusedHardwareSplitBrain` branch is forbidden. |
| E444 | type-checker/epistemic-silicon | error | parallel Kulisch136Acc shard merge (kulisch136_merge_*) omits homomorphic syndrome_join lattice reduction | ADR-053 (`γ`): merging parallel SLR/GPU `Kulisch136Acc` shards (`kulisch136_merge_slr`, `kulisch136_merge_gpu`, `kulisch136_merge_shards`) requires homomorphic `syndrome_join` / `syndrome_join_votes` or `kulisch136_merge_with_syndrome`. |
| E445 | type-checker/epistemic-silicon | error | hardware exactness requires a verified voter and two replicas matching an independent reference | Use `silicon_claim_exact` with distinct replicas, a separate reference, and inline conditioning on the same vote. |
| E446 | type-checker/epistemic | error | partial observation overlap in fuse_seq | ADR-034 §4. Use `fuse_joint2` or supply the common readings to `fuse_seq_overlap` when correction is justified. |
| E447 | type-checker/epistemic | error | shared reading through a nonlinear transformation | ADR-034 §9. Use `fuse_seq_first_order` or `fuse_joint_first_order` to accept approximate covariance. |
| E448 | driver/loss-ledger | error | loss budget exceeded, or loss ledger incomplete | Pharos Live: `souc build --max-loss=<grade>` refuses a compilation whose loss ledger composes above the grade; the line `loss budget exceeded: composed <grade>, budget <grade>; first offending event pass=<name> fn=<index> site=<site>` names the first event above the budget. A recording build (`--emit-loss-ledger` or `--max-loss`) is also refused, under every budget and without one, when its ledger is incomplete; the first line then says what happened, for example `the loss ledger overflowed its capacity of 65536 event(s)` or `the loss ledger is inconsistent: ...`. Exit status 1; neither the ELF nor the ledger exists afterwards, including files an earlier build left at those paths. Raise the budget, or remove the cause (for `f32_carried_as_f64`, the `f32` type; for `cse`, a float `b + a` beside `a + b`; for the `knowledge_*` passes, the dropped provenance). |
| E450 | type-checker/precision | error | invalid robust precision contract, lineage or correlation domain | Check distinct source bindings, quadratic axes, field number, budgets and the positive semidefinite correlation interval. |
| E451 | type-checker/precision | error | no feasible robust precision plan | Check the floors and output ceilings of the requested contract. |
| E464 | type-checker/evidence | error | invalid finite evidence inputs, domain or premise | Supply positional literals to `finite_evidence` and check the chosen relation's arity, domain and premise. |
| E465 | type-checker/evidence | error | evidence operations require Epistemic | Declare the `Epistemic` effect on the enclosing function. |
| E466 | type-checker/evidence | error | invalid evidence family, study, metric or projection | Keep the original family and study, use the matching metric and payload accessor, and obtain evidence through its constructor instead of a cast. |
| E467 | type-checker/evidence | error | checked evidence requires Panic | Declare `Panic` for `checked_evidence` or handle the attempt from `try_evidence`. |
| E468 | type-checker/evidence | error | invalid checked evidence shape or input type | Check the study and family literals and pass the relation's required number of positional `i64` inputs. |
| E470 | type-checker/evidence | error | an evidence attempt must be consumed exactly once | Route the attempt to one consumer on every reachable path. |
| E471 | type-checker/evidence | error | invalid evidence transition or handler signature | Match handlers to the attempt's study and family and keep domain and premise failures distinct. |
| E473 | type-checker/evidence | error | invalid worker input, result, join or recovery signature | Pair each attempt with its worker in order, match join parameters to worker results and check recovery return types. |
| E475 | type-checker/evidence | error | invalid test martingale: require Epistemic, null in 1..999 and three stakes in 0..1000 | Use immutable literal inputs with the Epistemic effect. |
| E476 | type-checker/evidence | error | invalid filtration transition, escaped handle or unconsumed prefix | Match a reveal with its prefix and stake, use only available observations and close every live prefix. |
| E-STRUCT-PATTERN | type-checker/pattern (lean_single) | error | Unsupported struct pattern or unknown field. Use `field`, `field: name`, `field: _`, or `..`. | — |
| E-NOT-IMPORTED | module-resolution | error | a bare call names a pub fn of a module the calling module does not import | Resolved through the caller's own `use` items: a named import, a glob, or a `pub use` re-export of a module that defines it. Before, every function in the module closure was callable from everywhere, and which body a name meant depended on what other modules loaded. Add the `use` item. Off switch `SOUNIO_IMPORT_HYGIENE=off`; `=report` lists violations without refusing. |
