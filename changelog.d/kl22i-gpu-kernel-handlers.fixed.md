A `handle<E> { body } with { on op() -> <expr> }` in a `kernel fn` body now
substitutes a matching `perform` with the clause body, and `resume(x)` is the
identity for such a tail handler. `perform` used to be an unhandled expression.

This is static substitution, not a handler stack: clauses must be a bare
expression with no parameters, and `return` clauses and catch-alls refuse. A
`perform` with no clause in scope still refuses, naming the operation.

Pinned by `handle_resume` and `handle_plain` in
`tests/gpu/gate_ptx_scalar_literals.sh`, both refusing on the previous compiler.
No device run: the evidence is structural PTX.
