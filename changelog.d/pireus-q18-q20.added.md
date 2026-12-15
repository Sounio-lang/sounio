Madaros checks direct calls to `sedenion_certify_q18_q20` for equality of
symmetric even lifting increments on a bounded input domain. E355 reports
the first differing magnitude or rejects invalid or nonliteral parameters.
The caller supplies the bound and parity for each intermediate operand.

The D step and inverse now support guarded Q18 coefficients with a Q20
fallback per shear. E355 checks the two cutoffs at direct call sites.
