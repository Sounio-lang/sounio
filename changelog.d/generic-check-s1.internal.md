Checker: a type-parameter kind (`TypeKind::TyParam`) and an argument list on
`TypeEntry` (`type_args`), the representation for checking generic items before
specializing them. Inert: nothing produces either yet, and every program compiles
to the same bytes as before (370 run-pass binaries and 200 compile-fail
diagnostics compared against main).
