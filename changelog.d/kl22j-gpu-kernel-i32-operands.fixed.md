Three operand positions still read an `i32` value out of an unwritten 64-bit
register: a `get_element_ptr` index (the address multiply), a `%` operand (the
division) and a shift count (the amount conversion, which hardcoded a `u64`
source). All three now convert the operand from its own class first.

The class comparison also stops treating `i64`/`u64` and `i32`/`u32` as
different: they are the same register, so a move between them needs no `cvt` and
the goldens for the already-correct paths are unchanged.

Pinned by `i32_index_rem_shift` in `tests/gpu/gate_ptx_scalar_literals.sh`,
failing on the previous compiler.
