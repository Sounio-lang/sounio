Madaros now checks decimal literal spelling in the module where it was parsed.
E327 rejects a decimal above 2^63 assigned to i64 even when an import changed
the active source buffer. Use an explicit u64 binding for an unsigned value.
Digits at the same offset in another file no longer cause a false refusal.
