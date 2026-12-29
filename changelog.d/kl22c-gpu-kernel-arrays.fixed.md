An array literal in a `kernel fn` body now lowers. It used to be lowered for its
elements' side effects and then refused, so `let w = [0.5, 1.5]` produced no
value at all.

The literal lives in a per-thread `.local` frame, declared once per kernel; the
elements are stored into it and an index reads back through the same space. The
address space is tracked per value, so a GEP keeps it and a load or store through
it emits `ld.local`/`st.local` rather than the global forms.

Bounds: constant-size literals of at most 64 elements, and the frame is per
thread, not shared memory. Pinned by `array_local` and `array_local_f64` in
`tests/gpu/gate_ptx_scalar_literals.sh`, both refusing on the previous compiler.
No device run: the evidence is structural PTX.
