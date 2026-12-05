The fields of `llm::gguf::GgufFile` are now private. A program outside
`llm/gguf` that reads or writes them (`gf.data`, `gf.ok`, `gf.n_kv`, ...) is
refused with E259. Before, any module could point `gf.data` at an address the
reader never mapped and make `gguf_find`, `gguf_kv_u32` and `gguf_kv_f32`
dereference it. Read the open status with the new `gguf_ok(&gf)`.
