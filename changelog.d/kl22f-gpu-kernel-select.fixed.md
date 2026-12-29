An `if` expression whose two arms are each a single bare expression now lowers to
a `selp` instead of a branch pair and a phi. `HLIR_OP_SELECT` had no lowering in
the GPU emitter at all, and nothing in the AST path emitted it.

The trade is explicit: a select evaluates both arms unconditionally, so an arm
containing a call runs on both paths. The phi path is still used whenever an arm
has more than one statement.

Pinned by `if_value` and `if_value_nested` in
`tests/gpu/gate_ptx_scalar_literals.sh`, both refusing on the previous compiler.
No device run: the evidence is structural PTX.
