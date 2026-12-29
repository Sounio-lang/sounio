A call to a user function inside a `kernel fn` body now lowers. It used to vanish
from the kernel and fail closed; the callee's blocks are now inlined into the
caller under a register and block-id offset, with the arguments copied into its
parameter registers and each return copied into the call's result. Registers are
global in this emitter, so the offset is the whole renaming and no PTX call ABI
is involved.

Two supporting defects fell with it: the GPU lowering only lowered kernels, so a
callee was not in the module at all, and a call was typed `i64` regardless of the
callee, so an `f64`-returning call landed in an integer register.

Bounds: same module only, inline depth 8, and a callee ending in a switch
refuses. Pinned by `call_inline`, `call_inline_nested`, `unknown_call` and
`thread_id_bad_axis` in `tests/gpu/gate_ptx_scalar_literals.sh`, all four
refusing on the previous compiler. No device run: the evidence is structural
PTX.
