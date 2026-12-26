The `cook-vec` provenance attribution is now explicit end to end. The
`cook-vec` receipt case carries `observation_id` naming the disclosed post-hoc
run `local-2026-12-25-cook-vec-annotation`, and the manifest verification
object qualifies job `14651` as the immutable historical observation of the
pre-annotation bytes. The task-context generator validates post-hoc
attribution coherence (declared observation, matching baseline, compiler
identity, and the per-case back-reference) and emits the per-case observation
ID and actual compiler SHA-256 in every context pack; the `bounded-vector`
pack now distinguishes the post-hoc compiler from the manifest's historical
profile, while ordinary controls keep their job `14651` attribution and the
manifest profile. The cookbook, the atlas, and the linked execution receipt
distinguish the two observations in prose; the job `14651` evidence is
preserved unchanged.
