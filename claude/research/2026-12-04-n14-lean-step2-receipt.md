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
