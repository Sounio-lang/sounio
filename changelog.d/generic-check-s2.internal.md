Checker: an opt-in pass (`SOUNIO_CHECK_GENERIC_BODIES=1`) that type-checks the
bodies of generic functions nothing instantiates. Today the specializer drops
those before checking, so an ill-typed generic body is accepted until its first
caller appears. With the variable unset nothing is parked and every program
compiles to the same bytes as before (370 run-pass binaries and 200 compile-fail
diagnostics compared against main). Not on by default yet: the current checker
reports spurious errors in generic bodies that call another generic with
`::<F>` or build a generic struct of the parameter (stdlib
`algebra/cayley_dickson_exact`), which the next slice addresses.
