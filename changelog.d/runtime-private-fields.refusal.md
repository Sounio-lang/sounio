The fields of `hetero::runtime::Runtime` are now private. A program outside
`hetero/runtime` that reads or writes them (`rt.ready`, `rt.exec`,
`rt.mmid_func`, ...) is refused with E259. Before, any module could mark a
Runtime ready or hand it a kernel handle the driver never issued. Use
`rt_ready(&rt)`, `rt_exec(&rt)` and the `rt_mmid_*` getters to read them, and
`rt_none()` for a Runtime with no driver.
