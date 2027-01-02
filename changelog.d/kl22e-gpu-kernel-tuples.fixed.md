A tuple literal in a `kernel fn` body now lowers. It used to be lowered for its
elements' side effects and then refused, so `let t = (1.5, 2.5)` produced no
value.

A tuple is lowered as a struct whose field names are the element indices, so
`t.0` hashes to the slot the literal wrote and the struct path carries it. It
inherits that path's bounds: the 16-slot hash layout, and a field read through
anything but a literal or a `var` slot falls back to `i64`.

Pinned by `tuple_local` in `tests/gpu/gate_ptx_scalar_literals.sh`, refusing on
the previous compiler. No device run: the evidence is structural PTX.
