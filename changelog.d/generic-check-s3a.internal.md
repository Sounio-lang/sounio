Checker: the opt-in check of never-instantiated generic bodies
(`SOUNIO_CHECK_GENERIC_BODIES=1`) now checks them against the unspecialized
program. When a generic fn had exactly one instantiation, the specializer had
already replaced it by its concrete clone, so an unused generic body calling it
with `::<F>` was checked against the concrete signature and refused with
E009/E002/E008. This was the only false-positive class measured with the check
on (the five run-pass programs that import `algebra::cayley_dickson_exact`).
