`Raw` is now a known effect (id 31): `with Raw` in a signature and `handle<Raw>`
blocks are accepted. With `SOUNIO_RAW_REPORT=1`, `madaros --check` prints one
`RAWSITE` line for each cast that makes or reinterprets a raw pointer
(integer to pointer, pointer or reference to integer, pointer to a pointer of
another pointee; the literal `0` is exempt) and for each call to `heap_free` or
`heap_realloc`, when the enclosing code neither declares nor handles `Raw`.
Nothing is refused yet: this is the report step before enforcement.
