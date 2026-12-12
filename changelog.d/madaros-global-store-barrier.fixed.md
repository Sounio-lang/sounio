Fixed Madaros region-store classification for module-global non-reference
scalars: positive `i64` counters are no longer mistaken for region handles.
The SLH-DSA SHA-2 C2 counter workaround was removed and its public positive
counter API is restored.
