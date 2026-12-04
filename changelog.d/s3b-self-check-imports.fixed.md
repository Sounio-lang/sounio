Madaros typechecks its own source again. The generic-body check (S3b) called
three `check/specializer` functions without importing them and one private
`check/types` function from another module; `madaros check` on the compiler
stopped with 3 E-NOT-IMPORTED and 4 E175 errors, so the self-compile fixed
point could not start. The calls are now imported and the function is public.
