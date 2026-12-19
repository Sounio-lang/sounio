# Predictions committed before measurement

For the GB10 standalone PTX run I predict zero value or NaN-class differences from rule A and x86, and 904 differences from rule B (446 mul, 458 fma). I predict zero differences for add and sub under both rules. On any available L4 or A5000 I predict the same counts and 508 signed zeros on the division separators with FTZ, 508 signed smallest normals without FTZ. The L4 and A5000 are serving and the Quadro is reserved for another lane.

For the Linux rotary run I predict that the two source paths share one table builder, that all 512 initialized rows have 128 words, and that a strict binary64 C++ transcription agrees word for word with a pinned native Linux reference. For Mac comparison my prediction is identical binary32 table bytes on the consumed prefix, despite possible binary64 differences. No Apple execution is part of this run.

Before the CPU checker and pinned rotary-reference job I predict that the Lean checker accepts the GB10 column under A and counts only the 904 boundary differences under B. I predict the unmodified table builder emits 262144 bytes for the configured capacity.

The dedicated native dump job repeats the 262144-byte prediction. The first batch script contained a shell quoting error after its independent Lean comparison.

Before the native retry (the compiler emitted a file without execute permission) and the portable C++ run, I predict equality across all 65536 words. The consumed prefix ends at position 156 inclusive.

For the direct keyed x86/GB10 comparison I predict zero value mismatches with NaNs compared by class. Both run logs should give 480 prompts, a longest prompt of 30 tokens and a final consumed position of 156.

Final replay with the original Sounio function embedded verbatim in the C++ source for inspection: I predict the source extraction check, both Lean gates and the full binary comparison pass again. Expected full-table SHA-256 from the first run is 6a0046489aa3bc54880f988cb9752a450e729fcd36f6738e26c2c8b305c29a61.
