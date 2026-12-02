Checker: the bodies of generic fns that nothing instantiates are now type-checked
by default (ADR draft "check generics before specializing them"). Before, such a
template was dropped by the specializer before type checking, so an ill-typed
body was accepted as long as nothing called it. A program with an ill-typed
unused generic fn that compiled before is now refused with the diagnostic of
its body (E001, E008, E316, ...), in the module that declares it.
`SOUNIO_CHECK_GENERIC_BODIES=0` restores the old behaviour. Measured before the
switch: stdlib 0/1753 modules change verdict; compile-fail 2/1042 differ, both
tests that expect E316 inside an unused generic and now get it; run-pass 0/400
differ.
