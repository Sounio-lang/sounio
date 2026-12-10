Formal N-26 T4 now models assertion-conditioned verdict certificates in
`formal/N26Certificate.lean`. It records the reason selected for each accepted
boundary, deduplicates the declarations used by a program, proves sufficiency,
no-padding and declaration dependence, and provides an independent checker with
a tacrolimus-like W4 witness. The checker recomputes from the certificate's
assertion list and never calls `certify`.
