`tensor2::Tensor2` now lives in `tensor2/ops`, and its fields are private
there. A program that reads or writes `t.data`, `t.rc`, `t.offset`,
`t.shape`, `t.dtype`, `t.device` or `t.owner` is refused with E259. Before,
any module could point `t.data` at an address the allocator never issued and
make `t2_get`, `t2_set` and `t2_release` dereference it. Use the `t2_*`
functions; the type is still re-exported from `tensor2`.
