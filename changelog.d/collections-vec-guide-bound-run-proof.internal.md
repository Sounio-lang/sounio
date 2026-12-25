The `collections::vec` run-proof is the guide-bound `cook-vec` example whose
activation was deferred from the earlier collections annotation PR. The test
now declares `//@ run-pass` and pins its existing `VEC_STDLIB_OK` marker, and
the coordinated guide update lands in the same change: the complete-source
snippets in `docs/llm-guide/cookbook.md` and `docs/llm-guide/examples.md`
carry the annotated bytes, and the example manifest records the new source
hash with `source_revision` advanced to the commit that introduces them. The
canonical harness now executes the proof instead of reporting a
`no-annotation` skip. Program behavior, assertions, and expected output are
unchanged. The job `14651` receipt in
`docs/llm-guide/example-results.json` is preserved as the historical record
of the pre-annotation bytes; the receipt/catalog resynchronization and the
fresh `cook-vec` observation land in the companion fragment
`collections-vec-receipt-resync.internal.md`.
