# C1 anomaly log

A01. Before the twin existed, the Madaros-built instrument invoked with
`sig` and input `8340404100` exited 0 with `8340404100`. Expected
`846a5369676e61747572653140404100`. The same build handled the first
ordinary round-trip and non-minimal-head probes. Investigate mode dispatch.
A minimal argv probe returned count 1 and argument 0 equal to `sig`.
This entrypoint excludes the executable from its argument count. Corrected
the caller and retained the binary regression case in the corpus.

A02. Job 34281 recorded 6/26 top-level canonical fixtures and 122/206
additional CBOR fields refused by both strict decoders. The archived
`results.tsv` preserves each byte offset and initial byte. The six
top-level fields contain true (f5) or null (f6); the additional fields
contain false (f4) or null (f6). These are major type 7, outside the C1
subset. P1 is false. The follow-up archive entrypoint admits exactly those
three canonical simple values. Replay the original strict rows and append
archive rows separately. This follow-up cannot change the P1 verdict.

A03. The initial cluster path probe (34279) ended with signal 53. It used
the client's mount path for worker stdout and produced no worker log.
Probe 34280 using the documented worker path completed and found Perl but
no C++ compiler on its assigned node. The run stages a locally built static
C++23 executable and compiles Sounio in node-local scratch.

The local wrapper also reported E-SRB-000 (invalid raw AST record on
closure report line 4; module unclassified, advisory UNKNOWN). Madaros
type-checking, native emission and execution succeeded. No science-boundary
qualification is claimed.
