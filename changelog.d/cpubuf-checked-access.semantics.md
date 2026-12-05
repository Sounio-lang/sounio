`ck_get` and `ck_set` (`tensor2::cpu_kernel`) now check their index against the
buffer length and stop the program with exit status 101 when it is outside
`[0, len)`, the same status as checked array indexing (ADR-023). The GEMM
kernels check their whole access window once on entry, `ck_max_abs_diff`
checks that the second buffer is at least as long as the first, and
`ck_alloc` / `ck_adopt` refuse a negative length. The check found one
out-of-range write: `tests/run-pass/serve_j_params.sio` gave
`sv_parse_params` a 5-slot buffer while it writes 6 parameters (the
`priority` slot added on 2026-11-06); the test now allocates 6.
