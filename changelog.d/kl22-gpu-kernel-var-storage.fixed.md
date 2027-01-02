A `var` local in a `kernel fn` body now gets a register slot in the slot's own
class, and `--backend gpu` emits it instead of refusing. The refusal was hiding
a worse defect: the slot's class was tagged from the *pointer* type of the slot
rather than the allocated type, and every identifier read was typed `i64`. An
`f64` `var` was therefore stored to `%fd` and loaded from `%rd` — different PTX
register files — so the arithmetic and the global store read registers nothing
ever wrote, and the kernel still assembled.

Three more shapes in the same family are fixed with it:

- A binary or comparison operand of another class is converted into the
  operation's class before the opcode reads it. Integer arithmetic is typed
  `i64` whatever the operand widths, so `acc + 2` on an `i32` local read the
  unwritten `%rd` half of the pair.
- A compound update (`acc *= 2.0`, `acc += 2`) reads the target in its declared
  class instead of a blanket `i64`.
- An omitted annotation takes the initializer's type: `var acc = 0.5` used to
  reach the slot as `void`, fall back to the slot's pointer type, and store 0.

`match` on literal patterns now lowers too — it used to run only its first arm,
unconditionally, for every thread. It is a comparison chain with a predicated
branch per case; guards, bindings and compound patterns still refuse.

An `if`-expression value now lowers too: it is a phi, eliminated by writing the
merged register at the end of each predecessor before its branch. The HLIR side
had been dropping the then-branch's tail value and typing the merge `void`, so
the phi was never built.

`i64`, `f64`, `f32`, `i32` and `bool` locals lower. A `bool` is a predicate
slot: the literal materialises with `mov.pred`, a bool cast goes through `selp`
because `cvt` has no predicate form, and a bool stored to global memory is
widened to a word first. Pinned by nine new cases in
`tests/gpu/gate_ptx_scalar_literals.sh`, each failing on the previous compiler.
No device run: the evidence is structural PTX, with no `ptxas` on the recording
host.
