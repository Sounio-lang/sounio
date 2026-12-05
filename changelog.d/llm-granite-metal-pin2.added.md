Granite-3.1-8B BF16 audit and the LLM v2 Metal/CUDA backend sources, requalified
on one pin (6fb4dc18fe) across Apple M5 Max Metal and L4 / RTX A5000 / RTX 8000.
The Metal bridge now exports the session ABI, and the runtime arena is mapped
anonymously because Darwin refuses a file-backed writable MAP_PRIVATE mapping of
`/dev/zero`. Adds the ADR-009 C++23 acceptance comparators and the exhaustive
Metal `precise::divide`/`precise::sqrt` fuzzers. The comparison of the Metal and
CUDA output TSVs over 61,440 tokens reports CROSS_BACKEND_IDENTICAL with every
mismatch counter at 0; receipt in the SOUNIO LANGUAGE project,
`claude/research/2026-11-28-granite-pin2-cuda-receipt.md`.
