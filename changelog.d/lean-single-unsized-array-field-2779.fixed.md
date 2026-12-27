lean_single gives an unsized `[T]` struct field one pointer slot and copies a
sized initializer onto the pool, so indexing no longer reads the next field
and the view survives the function that built it. A later by-value copy shares
that storage. `examples/showcase/effect_test_harness.sio` runs 3/3 on
lean_single again (#2779).
