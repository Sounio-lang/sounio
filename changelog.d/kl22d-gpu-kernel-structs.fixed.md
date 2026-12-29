A struct literal in a `kernel fn` body now lowers. It used to be lowered for its
fields' side effects and then refused, so `let p = P { x: 1.5 }` produced no
value.

The literal is 16 eight-byte slots in the per-thread local frame, and a field
lives at `(name hash % 16) * 8` — the same index the field-access lowering
already used. A field read is typed by the field, so an `f64` field loads as
`f64` instead of through a blanket `i64`, and a `var` struct keeps the local
address space through its slot.

Bounds: the 16-slot hash layout means two colliding field names share a slot, and
a field read through anything but a literal or a `var` slot falls back to `i64`.
Pinned by `struct_local` and `struct_local_assign` in
`tests/gpu/gate_ptx_scalar_literals.sh`, both refusing on the previous compiler.
No device run: the evidence is structural PTX.
