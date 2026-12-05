Checker: generic templates are now type-checked once, under their own type
parameters, when a multi-module program instantiates a generic (ADR draft
"check generics before specializing them", step S3b). Both multi-module lanes
(`check` and the build path) check the merged unspecialized items; call sites
are typed by substitution, so specialized copies are no longer re-checked.
Generic impl methods now lower their type parameters under the method's own
binder, as free functions do; this removes a false E008 in the body of a
generic method called without a turbofish (`kl3_method_turbofish_unsupported`)
and lets the checker drop a transitional rule that made a type parameter
compatible with any type of the same spelling. Measured against main on every
tests/** program and every stdlib module (7,906 checks, 3,589 runs): no verdict,
error set or program output changed, apart from 10 runs that stay censored at
360 s on both sides and one known nondeterministic timing line.
