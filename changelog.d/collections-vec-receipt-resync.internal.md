The `cook-vec` provenance contract is resynchronized after the run-proof
activation: `docs/llm-guide/task-map.json` and
`docs/llm-guide/example-results.json` advance `source_revision` to the
annotated baseline, and the `cook-vec` receipt case now records an actual
execution of the annotated bytes (post-hoc run
`local-2026-12-25-cook-vec-annotation`, 2026-12-25, exit `0`,
`VEC_STDLIB_OK`) instead of relabeling the job `14651` observation of the
pre-annotation bytes. Job `14651` remains the historical receipt: its 49
other cases are untouched, their sources verified byte-identical between the
old and new baselines, and the re-observation is disclosed under
`execution.post_hoc_observations` with its own compiler identity (the
current committed prebuilt; the job-14651 profile binary cannot execute
this checkout's stdlib). The cookbook states the exception next to the
receipt description and at the `cook-vec` recorded result.
