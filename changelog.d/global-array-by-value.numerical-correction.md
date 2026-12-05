A module-level fixed array of word scalars (`var G: [i64; N]`, `[f64; N]`,
`[i32; N]`, …) is now copied when it is used by value. Before this change the
native backend handed the array's raw BSS address on as if it were an array
object, so the receiver saw every element 4 positions late and silently
computed wrong numbers:

- passing `G` to a `[T; N]` parameter read `G[i+4]` and wrote through to
  the global (`bump(G)` changed `G[7]`);
- `var l = G` aliased `G` and read it shifted by 4;
- `x = G` stored garbage (one read gave 4609434218613702656 for 630);
- `var y: [i64; N] = G` read `G[i+4]`;
- an `[f64; 8]` global summed to 11.0 instead of 14.0.

Indexing `G[i]` directly was correct and is unchanged. Arrays of `i8`/`u8`
(packed bytes) and arrays of structs keep their previous lowering. The ADR-023
bounds probe found the defect in the compiler's own `lower.sio`. The new
`global_array_by_value_copy` run-pass test fails on the previous compiler and
passes now.
