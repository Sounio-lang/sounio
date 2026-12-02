`BigFrame.n_rows` is now private. While it was `pub`, any module could set it
past the rows actually allocated, and every column loop then read or wrote
beyond its buffer: on main 1bbaae4a4 a 2-row frame with `bf.n_rows = 1000000`
compiled, and `bf_col_sum` went from 3.0 to nan. Code outside `data/bigframe`
now sets the row count with `bf_set_nrows(&!bf, n)`, which panics unless
`0 <= n <= capacity`, and reads it with `bf_nrows`. The 198 writes in
`bigframe_ml`, `bigframe_np`, `bigframe_ops`, `bigframe_pd`, `bigframe_pd_ext`,
`bigframe_sp`, `bigframe_stats` and two tests were moved to the setter.
Witnesses: `tests/compile-fail/bigframe_n_rows_private.sio` (E259), and
`tests/ffi_posix/bigframe_set_nrows_{neg,over}.sio` (the setter panics for -1
and capacity + 1, checked out of process by `scripts/ci/ffi_posix_builtin_gate.sh`).
