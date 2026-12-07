Decision 14 makes the classified stdlib accessors reject invalid indices,
capacity failures, histogram buckets, and arena allocations with `Panic`.
The GGUF not-found sentinel remains documented and tested by its callers.
The LLM attention-ID allocation, dynamic-loader symbol buffer, and Qwen3 file
length guards now cover their previously reported boundary defects.
