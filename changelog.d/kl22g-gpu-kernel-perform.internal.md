`perform E.op(args)` in a `kernel fn` body now lowers to a call to `op` instead
of being an unhandled expression, so the refusal names the operation rather than
the op kind.

It still refuses: an effect declaration is a signature with no body, and a
kernel has no handler stack to dispatch through. Pinned as a refusal by
`perform_op` in `tests/gpu/gate_ptx_scalar_literals.sh`.
