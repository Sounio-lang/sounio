<!-- docs:meta
topic_id: repo.docs.evidence.gen2-fixpoint.2e008d3bad7be238edafdad331b7f331d19eaafcba9962801d1c2ce1ec4ac4ed
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.evidence.gen2-fixpoint.2e008d3bad7be238edafdad331b7f331d19eaafcba9962801d1c2ce1ec4ac4ed
-->

# Composed source models fixed point

Slurm job 63752 on r740b-r740b-proxmox tested commit `df5ee7d1409d67459dbf9e2e0efeb6f53c894008` from archive
SHA-256 `97aacec8c878bbafd7115ab1600164dad89545810c76ca71b3879f72baad646b`. See the [receipt](2e008d3bad7be238edafdad331b7f331d19eaafcba9962801d1c2ce1ec4ac4ed.receipt)
for the compiler hashes.

The job built Gen1 with `scripts/ci/build_modular_madaros.sh`. Its hash
matched the GitHub Actions artifact from run `52919048179`.
The fixpoint run of `scripts/ci/madaros_fixed_point_gate.sh` took
8565 seconds with peak child RSS 36376728 KiB. Gen1 checked the compiler
with zero errors. Gen2 reported 15124 merged IR functions
and 148 accumulations.
Gen2 and Gen3 compared byte for byte. The independent rerun of
`scripts/ci/madaros_gen1_gen2_ir_parity_gate.sh` matched six programs.

Gen1 and Gen2 ran the four expected temporal box histories and the
nested, payload, pair and exits linear refill programs. Gen2 passed
14 flow controls, 144 temporal histories and 164 box histories across
125 boxes including 71 invalid configurations.
Both generations also produced identical worker outputs across ten
input lengths from zero through 10,001 bytes.
Each generation matched the four expected precision rows for both cubic
and quartic cancellation.
Independent writers produced byte-identical V4 records. Each generation
read the other generation's record and recovered a signed contrast of -7.
Runtime study writers matched the static record at study 42. The other
generation read the same contrast for study 42 and refused study 43.
Source model writers produced identical bytes. Both readers accepted
the other writer's record, then rejected it with a changed literal whose
integer output at the recorded inputs is still 150.
Both generations matched the Lean ModelComposition.generate fixtures
for composed, diamond and split. The two grids each include 1,024 cases
and one boundary row.
The committed lean_single compiler also reproduced its own executable before Gen1 was built.
Both user-defined loss model writers retained 3 of 20 and matched the literal record despite a later reassignment to 4.
Both generations retained study 42 across argument mutations and rejected an initially invalid ID despite later reassignment.

Both generations matched the mutable-input record to the literal record,
passed the ten joint correlation checks from #4147,
checked the tabular ingest module, passed the two
phonon clients, counted three bytes with an embedded NUL and ran the six review cases from #4087. The retained
compilers separately passed scripts/ci/model_composition_gate.sh,scripts/ci/source_models_gate.sh.
These results apply to this compiler input key. Self-compilation alone
does not establish semantic correctness.
