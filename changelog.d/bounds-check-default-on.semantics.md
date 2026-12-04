Madaros now checks array indices by default (ADR-023 §1). Indexing a local
array, an array parameter passed by value, or an array struct field compares
the index with the array's length, and an index out of range stops the
program with exit status 101 instead of reading or writing outside the
array. Set `SOUNIO_NV2_BOUNDS_CHECK=0` at compile time to build without the
check. Global arrays reached through a reference are not checked yet. Over
the 3,244 run-pass programs, turning the check on changed no outcome and no
output.
