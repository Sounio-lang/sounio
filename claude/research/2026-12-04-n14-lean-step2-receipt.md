## Prediction before proof

A trusted module can contain a Raw-declaring function in addition to the function with a handler that puts this module in the trusted base. D1′ is a condition on discharge. H2 covers untainted operands. I predict that the stated assumptions leave a tainted operation in such a Raw-declaring function unconstrained. This depends on the distinction between membership in a module and dynamic scope of discharge. A closed program may also need an entry-effect restriction.

T1b needs preservation of the invariant across payload updates following issuance and well-formed initial values. An origin tag alone does not imply either condition. For T4, coverage means membership in at least one declared simplex; the step-1 intersection lemma exhibits two witnesses for mask 17.

## Partial outcome

Lean 4.33.0 (d8b1897832) checked the event-level projection in SounioModulePrivacy.lean. A module containing a handler may also contain a Raw-declaring entry. An unhandled parameter-derived read in that entry satisfies the local D1′, H2 and H5 constraints. Under those assumptions its origin is unconstrained. A sufficient extra local hypothesis is that a successful raw read outside a handler has untainted operands. A closed-entry or call-chain discipline would need a separate theorem establishing that hypothesis. Pointer provenance alone has not been shown sufficient.

The original and handled P12 effect projections and the tainted handler projection have the predicted verdicts. These checks concern abstract events. Program reachability, E259, checked indexing, the full T1–T4 proofs and compiler correspondence remain open.

## Kernel audit

The four event witnesses use propext. The sufficient local coverage lemma is axiom-free.

## Entry and calls

A deterministic tail-call projection now derives the forged event from a Raw entry in two steps. For this projection, a pure entry is sufficient: ordinary calls preserve purity, and effect coverage forces a successful read in a pure function through discharge. Induction over the number of steps establishes issuance of every observed value. This sufficiency result does not establish necessity for individual programs or cover general calls, returns and heap evolution. Both new theorems use only propext.

At head 1dcfe002b the Impact job failed its changelog fragment check, skipping Lean Proofs. This revision adds the internal changelog fragment required by the job.

## Conditional bridge and Revision 2

The step-1 import supplies covering_sound. For a pure root in the tail-call projection, pure_entry_system_face proves existence of a covering simplex assuming issued observations have accepted payloads. Preservation of that assumption through constructors and updates is open. The axiom report records propext and Quot.sound.

Revision 2 lives in a separate module importing Revision 1. In the typed-observation projection, d1pp_sound is simultaneous over all handles and proceeds by induction on the observation trace. Its seed hypothesis requires initial issuance. Its raw-read rule explicitly assumes discharge for handled operations, coverage of unhandled operations, and H2 applied after declassification. This proof establishes conditional sufficiency of the projected rules. D1″ adoption and Madaros correspondence are open.

The CpuBuf example declassifies an own projection from a locally issued handle with arbitrary parameter-derived length. The transport lemma checks copies, moves, returns, aggregates, references and reads of an actual stored handle. These constructors project value identity; they do not establish the compiler's lowering behavior. The public-field example preserves issuance while breaking the payload invariant. Under post-declassification H2 a forge through that projection cannot demonstrate independent necessity of condition (i) for issuance.

pointer_sources_closed uses structural induction over pointer derivations. Its entry, null and address-of exclusions are explicit. It classifies moved reallocation as fresh and retained reallocation by the original source. An earlier handle can survive reallocation only when the typed load finds the issued handle at its new address. Dynamic stale-reference detection remains outside this projection. In the checkout, self-hosted/check/check.sio registers heap_realloc and self-hosted/ir/lower.sio documents addresses of caller slots, so a correspondence proof must account for both.

Kernel results: d1pp_sound and pointer_sources_closed use propext. local_cpuBuf, transport_origin and public_payload_counterexample are axiom-free.

The before/after local witness evaluates ck_ptr to the supplied pointer while the taint bit changes from true to false. Derived offsets inherit the base source; Madaros HLIR includes get-element-pointer and get-field-pointer operations (self-hosted/hlir/lower.sio). The same source explicitly lowers a null pointer constant. self-hosted/native/codegen_x86_linux.sio has realloc(NULL,n) as allocation, permits movement, and has refusal/failure paths. T6 classifies successful derivations only. It does not classify null as usable storage or certify the native implementation.

The raw observation rule resolves a concrete heap lookup. Heap contents and private operands must be drawn from earlier observations; those history obligations are an explicit abstraction of typed storage and evaluation. Issuance of the returned handle follows by induction. operands_and_heap_issued extends the conclusion to private suboperands and live typed cells (propext). The model still takes each heap snapshot as input and does not derive these obligations from general store transitions.

public_update_reachable constructs a two-observation trace that issues a handle and then writes its public pointer payload. The updated handle retains its issued origin and violates the original zero-payload invariant. d1pp_sound covers that transition without condition (i). The witness is axiom-free.

## Bounds, field visibility and coverage

uniform_read_iff_untainted proves necessity and sufficiency for a *uniform* issuance guarantee under revised H2 for a successful read with arbitrary observed origin. This event-level characterization is more precise than requiring every entry to be pure.

The flat slot model defines checked and unchecked indexing of an array extent. A checked out-of-range index exits with status 101. For every successful checked update, all heap cells outside the array extent are unchanged. One two-cell witness shows an unchecked index changing an adjacent private payload while retaining its issued label. Together with the public-update trace this distinguishes necessity for payload preservation from necessity for issuance.

Resolved-field judgments refuse foreign private reads, writes, nested projections, references, dereferences, literals and patterns, while allowing a call to an accessor whose body and owner come from a fixed declaration table. The theorem checks these classes; numbering individual historical probes requires their source receipt. These projected judgments do not connect the read-event table to a single full-program typing derivation.

## Operational refinement of T5 and T6

SounioPrivateExecution executes one module's straight-line body with a register, an initially empty heap, a construction/update history and checked instruction permissions. Construction is authorized only for the current module and can otherwise produce a forged label in the unrestricted evaluator. A mapped byte cell can also decode to a forged value. Foreign typed cells and unmapped cells fault. The core syntax covers typed stores, byte writes, public payload updates and typed reads through a resolved parameter, allocation-origin operand or private projection.

From an empty start, d1pp_execution_sound proves all register and typed heap values issued for every successful prefix of a well-typed pure body satisfying H2Along. History membership and store alignment are derived by induction on the actual transitions. The only private projected operand reads the live register. Coverage follows from the effect check: a pure body can only perform a raw read in a handler with an untainted operand. H2Along remains an external module obligation, expressed as absence of a byte cell at the resolved untainted read. It does not mention issuance. The fresh-read witness shows this obligation is independent of effect checking. A nonempty local constructor/store/read round trip satisfies the typing and H2 premises. General call/return integration remains open.

The pointer interpreter starts with no slots, pointers or parameters. For all successful closed executions satisfying the core policy, reachable_pointer_sources derives a revised classification without PointerInputOK. Each payload root carries the actual issued handle. An unrestricted list of pointer values needs a null root: original_roots_incomplete constructs a one-instruction execution reaching zero from a null constant. No claim of successful dereference is made. A declared local followed by address-of and copy yields a nonzero place-rooted IR address. Source-level borrowing yields a reference; if the accounting follows the backing slot allocation, its allocation can instead be the root. Open pointer parameters require an input contract. The model does not establish a source/IR or compiler correspondence.

## Review 1 outcome

The new SounioRawCallStack machine executes a loaded function table, callee arguments, saved continuations, returns, tagged cells at integer addresses, private construction, public bound updates, indexed addresses, R1/R2/R3, borrowing and typed reads/writes. The two policies share the same step and unfiltered Reach. Modes only select the discharge metadata. The state starts without a pointer or an issued object. A mismatched cell decodes to a forged value; unmapped or null dereferences fault. Calls retain argument provenance and restore the caller continuation. The representation keeps tagged private values and provenance in the active register, typed cells and saved arguments. It models one scalar/handle register and one pointer register, with elaborated handler flags on commands. It does not cover arbitrary source syntax, general type inference, recursion termination, stack-slot lifetime checking or the full Madaros type system.

The positive shared theorem requires checked operands/field ownership/effects/discharge and three separate runtime obligations over reachable commands:

1. H2 on untainted typed reads in a trusted module requires the actual mapped cell's runtime tag to match the requested type. Trust is computed from handlers in the loaded module. H2 contains no issuance assertion.
2. UnmaskedCoverage covers the corresponding successful observations for a tainted operand outside discharge in a trusted module. A function can have Raw in its effect row without being inside a handler at that instruction.
3. BoundaryCoverage requires successful typed observations in an untrusted module to have the matching runtime tag. This is an extra cross-module obligation. Neither function effect rows nor H2 restricted to the trusted module constrain that use after a pointer crosses a call. A possible trusted-side alternative would validate exports and preserve their cell tags across subsequent writes; that alternative has not been proved.

The kernel checked boundary_run, boundary_forged_reachable and boundary_all_other_checks. In this closed abstract program all functions are pure, a trusted module handles a cast, and the ordinary callee receives a pointer with the declared target type. In five transitions an incompatible typed observation in the untrusted module produces forged. Both modes meet their effect/discharge, H2 and unmasked coverage checks along this entire prefix. The example blocks T1 and T5 under just the listed read-scoped premises in this fragment. H2 strengthened to constrain pointer exports at casts would be a different premise.

The BigFrame-style public-bound witness visits a neighboring allocation after increasing the public extent. The successful incompatible load in the trusted handler produces forged and violates H2. Thus it cannot independently falsify issuance while satisfying the untainted-read H2 check. Earlier public-write and index witnesses still establish violations of payload preservation in their respective projections.

The T6 result explicitly enumerates allocation, R1, R3, issued handle payload, null and place roots across calls and on saved arguments. Null loads and stores fault. A closed call returns a place-rooted pointer after borrowing and direct ref-to-raw conversion with unchanged pointee. The source fixture tests/run-pass/raw_ptr_of_managed_object.sio:62 uses this same-pointee conversion. R1/R2 describe integer conversions; the brief's R3 mentions differently typed raw pointers. The rule for direct reference-to-raw conversion must be specified. The fragment charges Raw for that operation explicitly. The separate straight-line projection covers realloc retention/movement. General realloc and invalidation inside the call-stack machine are open.

### Per-theorem scope

Class (a) is an abstract judgment, event, helper, or assumed observation trace. Class (b) uses an executable transition of a declared fragment or supports its operational induction. Class (c) is the original full language claim. The class (c) list is empty. The theorem names below are qualified by their module's namespace in the kernel report.

| Module | Class | Theorems |
| --- | --- | --- |
| SounioModulePrivacy | a | `listed_rules_allow_unhandled_entry`, `issued_read_of_covered_operands`, `outside_p12_needs_raw`, `handled_p12_fails_h2`, `parameter_read_fails_discharge`, `uniform_read_iff_untainted`, `foreign_private_refused` |
| SounioModulePrivacy | b | `raw_entry_reaches_forged`, `pure_step`, `pure_entry_issued`, `pure_entry_system_face`, `checked_index_exits`, `checked_write_frames_other_cells`, `neighboring_index_witness` |
| SounioPrivateOperands | a | `local_cpuBuf`, `local_ck_ptr_before_after`, `transport_origin`, `d1pp_sound`, `operands_and_heap_issued`, `public_payload_counterexample`, `public_update_reachable`, `pointer_sources_closed`, `additional_pointer_roots` |
| SounioPrivateExecution | a | `record_consistent`, `write_consistent`, `pure_read_coverage` |
| SounioPrivateExecution | b | `empty_consistent`, `step_consistent`, `execution_consistent`, `d1pp_execution_sound`, `typed_fresh_requires_h2`, `issued_local_roundtrip`, `reachable_place_pointer`, `reachable_null_pointer`, `original_roots_incomplete`, `ptr_step_consistent`, `prun_consistent`, `reachable_pointer_sources` |
| SounioRawCallStack | a | `checked_match`, `put_ok`, `resolved_data`, `decode_ok`, `ptr_at_ok`, `param_ok`, `stack_cons`, `emptyOK`, `mismatched_decode_is_forged`, `h2_excludes_mismatched_load`, `enumerate` |
| SounioRawCallStack | b | `local_preserves`, `step_preserves`, `enter_ok`, `shared_issued`, `t1_issued_only`, `t5_d1pp_sound`, `t6_reachable_sources`, `iterate_reaches`, `boundary_run`, `boundary_forged_reachable`, `boundary_all_other_checks`, `null_load_store_fault`, `pointer_sources_across_calls`, `borrowed_pointer_returns`, `public_bound_forge_conflicts_h2` |

Lean 4.33.0, full lake build: 281 jobs successful. All 64 declared theorems have distinct kernel audit lines; the only axioms reported are propext and Quot.sound. The draft body contains the output.

## Export correction and alias tests

The original trusted-read H2 and its five-step counterexample remain in SounioRawCallStack. SounioExportPermissions runs exactly that machine. A grant stores an integer base, a half-open extent and a nominal module/type pair. Export validates all non-null mapped cells in that extent against the target type. Faulting null and unmapped addresses impose no initial tag requirement. The calling machine starts without pointer arguments. An external pointer at entry would require an initial grant. The flat model does not track allocation identity, byte size, overflow or liveness; a same-tag neighbor is not distinguishable from an element of the original allocation. The theorem concerns issuance, not allocation safety.

The original handoff fails for every proposed grant covering its target. A separate 13-step program has exactly two trusted-to-untrusted crossings. The first hands off a correctly tagged cell. The second returns a null pointer with no private target. Both handoffs validate. A trusted writer retags the first cell through an alias before the second crossing; the untrusted function then recovers its saved pointer argument and reaches a forged value. Both modes satisfy the original effect, H2, and unmasked checks throughout this prefix. The relevant H2 is the existing read-scoped condition; a stronger H2 that already constrains such writes adds the missing premise. Dropping the grant alone leaves the saved alias intact. A compatible alias update that changes the payload while retaining the tag passes the write rule and returns the updated issued value.

For a fixed set of live grants, write_condition_exact proves that checking the one affected address is necessary and sufficient to preserve their heap-tag property at a successful transition. Allocations, local-slot creation and stores are the heap-changing operations in this machine. Every writer, including an alias holder, must respect an overlapping grant. Ordinary changes outside grant extents and same-tag updates are allowed. The conservative ledger retains grants for the whole run; early release or generation-based revocation needs its own proof covering active registers and suspended arguments. Free/realloc invalidation is outside this shared machine.

The positive contract checks call and return transfers, mutations, and untrusted index derivations against the granted extent. It checks no runtime tag at the untrusted load. Induction derives coverage of every typed pointer in the active client register and every saved client argument. boundary_from_exports derives BoundaryCoverage from those facts and nominal typing. issued_with_export_correction proves conditional issuance for both D1 modes using original trusted H2 plus the independent trusted unmasked obligation. This establishes sufficiency in class (b). Exactness is local to write preservation with a fixed live ledger; no global least protocol or implementation in Madaros is claimed.

| Module | Class | Theorems |
| --- | --- | --- |
| SounioExportPermissions | a | `one_cell_valid`, `recovered_match`, `extend_cert`, `empty_ptr_cert`, `untyped_ptr_cert`, `param_cert`, `shift_cert`, `no_client_raw`, `saved_cons`, `extend_saved` |
| SounioExportPermissions | b | `first_bad_export_rejected`, `alias_export_first_valid`, `alias_export_return_valid`, `alias_invalidates_handoff`, `local_heap_exact`, `step_heap_exact`, `mutation_preserves_ledger`, `write_condition_exact`, `local_client_cert`, `tracked_step`, `account_reach`, `forget_ledger`, `initial_tracked`, `live_grants`, `boundary_from_exports`, `issued_with_export_correction`, `alias_writer_rejected`, `dropping_grant_leaves_saved_alias`, `alias_only_two_exports`, `alias_other_checks`, `same_tag_alias_write_allowed` |

The full Lean 4.33.0 package build passed (283 jobs). All 95 theorems in the five contribution modules have distinct reports; only propext and Quot.sound occur.
