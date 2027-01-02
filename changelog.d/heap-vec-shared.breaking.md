Copies of a generic `HeapVec<T>` now share length, capacity and storage
through growth. Recompile callers and use the constructors in place of
struct literals. Construction now requires the `Alloc` and `Mut` effects.
For elements larger than one word, pass the padded element size in bytes
to `with_stride`. Free the vector once after the last use of all copies.
