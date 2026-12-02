`BigFrame.n_rows` is now private. While it was `pub`, any module could set it
past the rows actually allocated, and every column loop then read or wrote
beyond its buffer: on main 1bbaae4a4 a 2-row frame with `bf.n_rows = 1000000`
compiled, and `bf_col_sum` went from 3.0 to nan. Code outside `data/bigframe`
now sets the row count with `bf_set_nrows(&!bf, n)`, which panics unless
`0 <= n <= capacity`, and reads it with `bf_nrows`. The 180 writes in
`bigframe_ml`, `bigframe_np`, `bigframe_ops`, `bigframe_pd`, `bigframe_pd_ext`,
`bigframe_sp` and two tests were moved to the setter. Witness:
`tests/compile-fail/bigframe_n_rows_private.sio` (E259).
