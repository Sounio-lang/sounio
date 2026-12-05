The fields of `tensor2::cpu_kernel::CpuBuf` are now private. A program
outside `tensor2/cpu_kernel` that reads or writes `b.data` or `b.len` is
refused with E259. Before, any module could point `b.data` at an address no
allocator issued and make `ck_get`, `ck_set` and the GPU staging copies use
it. Read them with `ck_ptr(&b)` and `ck_len(&b)`; shrink with
`ck_truncate(&!b, n)`; build with `ck_alloc`, `ck_empty`, `ck_view` or, for
memory allocated elsewhere, `ck_adopt`.
