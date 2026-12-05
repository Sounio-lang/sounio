CI now compiles the native LLM backend and runs its CPU witnesses on every pull
request (`scripts/ci/llm_cpu_witness_gate.sh`, in the current-source Madaros
job): raw-memory and byte-pointer contracts, the page arena and file-backed
shard, the Granite top-2 over a 49,155-wide vocabulary, the Q4 SoA CPU
reference, per-token provenance labels in `serve.sio`, and the phase-7 checks.
Before this, no job compiled `stdlib/llm/` or ran `tests/llm/`. The first run
found `tests/llm/llm_phase7_blindada.sio` calling `ptr_write_u32_le` without
importing it, which Madaros has refused since bare calls resolve through the
caller's own `use` items; the import is added.
