<!-- docs:meta
topic_id: repo.docs.inventory
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.inventory
-->

# Docs Inventory — Area C (pruning)

Pinned commit: e787101ea200af73e9ba956537e55397a1a51a0b (origin/main, 2026-12-12, train 10 merge).
Inventory date: 2026-12-12, re-verified after rebase. Scope: every top-level docs
markdown file and every docs subdirectory, Area C only.

Method: each file or directory was checked against the pinned commit. A verdict of
stale or superseded always names evidence: a file path with line number at the pinned
commit, a named fixture, or an ADR. Rows marked unverified name no evidence and need
an owner check. Record directories (evidence, audit, decisions, dissertation, compiler)
are listed as record-kept without being read through, except for two minimal
reference checks of ADR titles cited by other files. Files owned by areas A and B are
listed as being rewritten and were not moved or edited. The Box-Kite diagnostic is
worded for the merged state: train 10 disambiguated E350 (truncation refusal,
decision 22) from E354 (Box-Kite).

Conventions: current means the content matches the pinned commit. Stale means parts
are wrong or outdated. Stale-needs-owner means the content is dated or unvalidated and
the owning team must confirm, update, or archive it. Superseded means a newer source
covers the same ground. Record-kept means a frozen record that stays. Being rewritten
means owned by area A or B. Unverified means no check was performed.

## Top-level docs files inventoried by Area C

| path | last change | verdict | evidence for the verdict | action |
|------|-------------|---------|--------------------------|--------|
| docs/ARCHITECTS_GUIDE.md | 18a17c99ef 2026-10-12 | stale, needs owner | own header declares last_validated unvalidated, docs/ARCHITECTS_GUIDE.md:5 at pinned commit | owner validates methodology or archives |
| docs/codebase_overview.md | 18a17c99ef 2026-10-12 | stale | layer map names a crates directory for Rust-side infrastructure, but crates is absent at the pinned commit (git cat-file check) | owner removes the crates layer and revalidates paths |
| docs/COMPETITIVE_POSITION_2026.md | e31b87b5d6 2026-11-16 | stale, needs owner | own text keeps April 2026 sections unchanged, docs/COMPETITIVE_POSITION_2026.md:15 at pinned commit, predating ADR-032 amendment A1 of 2026-12-09 | owner refreshes or archives the April sections |
| docs/FEATURE_FLAGS.md | 18a17c99ef 2026-10-12 | stale | page quotes a retired cargo-feature info surface (Enabled Backends with --features jit and llvm, docs/FEATURE_FLAGS.md:31-39); no cargo feature engine model exists at the pinned commit (crates/ absent, no --features flag in bin/souc), and the page anchors its engine claim to docs/RELEASE_POLICY.md, itself stale | owner rewrites around the current launcher or archives |
| docs/MANIFESTO.md | 18a17c99ef 2026-10-12 | stale | examples call ep_div without its required effects (docs/MANIFESTO.md:82; stdlib/epistemic/knowledge.sio:183 requires with Div, Panic) and use an Action enum absent from stdlib (docs/MANIFESTO.md:94-105); header unvalidated (docs/MANIFESTO.md:5); category-novelty phrasing (docs/MANIFESTO.md:38-42) | owner refreshes examples or archives |
| docs/MIGRATION_2026_03_16.md | 18a17c99ef 2026-10-12 | superseded | dated 2026-03-16 note pinned to branch main at b0f1bea7 with a boot2g v1/v2 comparison narrative, predating the train merge lane in docs/process/trains.md:1-10 | moved to docs/archived, stub left at old path |
| docs/MIGRATION_GUIDE.md | 18a17c99ef 2026-10-12 | superseded | covers only the 1.0.0-beta.4 to beta.6 step of 2026-03-21 and was last validated 2026-04-12, while the language is now edition 2026 per docs/RELEASE_POLICY.md:17 | moved to docs/archived, stub left at old path |
| docs/RELEASE_POLICY.md | 225795919f 2026-10-24 | stale | line 17 assigns Edition 2027 to ADR-015, but docs/decisions/adr-015-lexical-structure.md:10 is the lexical-structure ruling, not editions | owner fixes the ADR reference and revalidates against CITATION.cff |
| docs/TESTING.md | 18a17c99ef 2026-10-12 | stale | instructs a cargo build plus target/release/souc at docs/TESTING.md:22-23, but crates is absent at the pinned commit and the entrypoint is the bin/souc launcher, bin/souc:1-10 | owner rewrites around bin/souc and make targets or archives |
| docs/VALIDATION_INTEGRATION_SUMMARY.md | 9a2e72d454 2026-10-28 | stale | claims GitHub and GitLab validation workflows, but .github/workflows/sounio-validation.yml and .gitlab-ci.yml are both absent at the pinned commit | owner updates to existing gates or archives |
| docs/WEBSITE_FEATURES.md | 9a2e72d454 2026-10-28 | stale | page repeats the retired cargo-feature info surface (Cranelift JIT rebuild flags, a checked JIT profile, docs/WEBSITE_FEATURES.md:21-33) with no cargo feature engine model at the pinned commit (crates/ absent, no --features flag in bin/souc) | owner rewrites around the current launcher or archives |
| docs/n26-factor-model.md | c0b9a60437 2026-12-09 | current | validated 2026-12-09 per own header and formal/N26FactorModel.lean present at the pinned commit | none |
| docs/pbpk28_gpu_parity_bench.md | cf312ae18f 2026-11-02 | stale, needs owner | record pinned to one branch and commit of 2026-10-31, predating later train PBPK work | owner freezes it as a record or moves it to evidence |
| docs/sounio_vs_python.md | e31b87b5d6 2026-11-16 | stale | hello-world example uses docs/sounio_vs_python.md:25 without a return type, while pinned examples/hello.sio:3 declares the return type; later sections of the same file use the typed form at docs/sounio_vs_python.md:267 | owner unifies the syntax or archives |
| docs/test-infrastructure-v2.md | 69e163fe09 2026-08-25 | stale | embedded sample uses an untyped fn main() (docs/test-infrastructure-v2.md:120); header last validated 2026-08-24 while runner flags were never re-verified | owner updates flags and sample syntax |

## Files owned by areas A and B (not moved, not edited)

Re-checked against the pinned commit: docs/STATUS.md is still absent from the tree,
docs/reference still holds 3 files, docs/QUICK_START_GUIDE.md is still standalone,
docs/guide still holds 18 files, and docs/snippets/ does not exist yet (areas A and B
had not merged at the pinned commit).

| path | last change | verdict | action |
|------|-------------|---------|--------|
| README.md | 0de85dbc6c 2026-11-22 | being rewritten (area A/B) | none, owned elsewhere |
| llms.txt | f44cdee668 2026-10-28 | being rewritten (area A/B) | none, owned elsewhere |
| docs/README.md | 9a2e72d454 2026-10-28 | being rewritten (area A/B) | none, owned elsewhere |
| docs/STATUS.md | absent from tree | being rewritten (area A/B) | none, owned elsewhere; note the file does not exist |
| docs/MADAROS_STATUS.md | 9a2e72d454 2026-10-28 | being rewritten (area A/B) | none, owned elsewhere |
| docs/GETTING_STARTED.md | 2c20910bb5 2026-10-15 | being rewritten (area A/B) | none, owned elsewhere |
| docs/QUICK_START_GUIDE.md | 2c20910bb5 2026-10-15 | being rewritten (area A/B) | none, owned elsewhere |
| docs/guide (18 files) | eb04e1bc37 2026-11-16 latest | being rewritten (area A/B) | none, owned elsewhere |
| docs/COOKBOOK.md | 2c20910bb5 2026-10-15 | being rewritten (area A/B) | none, owned elsewhere |
| docs/FAQ.md | 7f1380004f 2026-11-08 | being rewritten (area A/B) | none, owned elsewhere |
| docs/GLOSSARY.md | 05d2531a15 2026-10-25 | being rewritten (area A/B) | none, owned elsewhere |
| docs/EXACT_CORE.md | 655550eac4 2026-10-04 | being rewritten (area A/B) | none, owned elsewhere |
| docs/reference (3 files) | 1f813c1b00 2026-10-27 latest | being rewritten (area A/B) | none, owned elsewhere |

## Record directories (kept, not read through)

| path | verdict | action |
|------|---------|--------|
| docs/evidence | record, kept | none |
| docs/audit | record, kept | none |
| docs/decisions | record, kept | none |
| docs/dissertation | record, kept | none |
| docs/compiler | record, kept | none |

## Subdirectories inventoried by Area C

| path | last change | verdict | evidence for the verdict | action |
|------|-------------|---------|--------------------------|--------|
| docs/architecture | e31b87b5d6 2026-11-16, 34 files | stale, needs owner | sampled notes are dated 2026-08-16 to 2026-08-18 and predate ADR-032 amendment A1 of 2026-12-09 | owner confirms checker notes against self-hosted/check |
| docs/archived | 9a2e72d454 2026-10-28, 28 files | current | long-standing archive store for superseded pages | receives the two moves below |
| docs/assets | 48ca2fa600 2026-10-26, 8 files | current | pruning pass of 2026-10-26 removed unreferenced images, leaving referenced covers and lockups | none |
| docs/brand | cbc6154d67 2026-10-27, 44 files | stale, needs owner | last touched by the 2026-10-27 orphan-removal pass, unvalidated, predating December changes | owner confirms remaining assets are referenced |
| docs/chemistry | 47c4348199 2026-09-15, 1 file | stale, needs owner | single domain note untouched since September, predating later stdlib work | owner validates or archives |
| docs/contributor-guide | 18a17c99ef 2026-10-12, 4 files | stale, needs owner | workflow guide carries its own warning that cargo-era commands do not work, docs/contributor-guide/DEVELOPER_WORKFLOW.md:11; listed make targets confirmed present in Makefile lines 31, 53, 61, 101, 140 at the pinned commit | owner confirms remaining path mappings then marks validated |
| docs/demos | d161648758 2026-04-05, 2 files | stale, needs owner | April recovery snapshot of a PBPK demo page and figure, never revalidated | owner confirms the demo still runs or archives it |
| docs/design | ca3c012d35 2026-11-16, 7 files | stale, needs owner | native Windows and graphics roadmaps unvalidated and predating December changes | owner confirms or closes each roadmap |
| docs/ecosystem | 18a17c99ef 2026-10-12, 19 files | stale, needs owner | extraction inventory states extraction is not executed, docs/ecosystem/PHYSICAL_EXTRACTION_INVENTORY.md:12 at pinned commit | owner confirms the set or archives it |
| docs/el | 27a2821f5e 2026-12-05, 9 files | unverified | Greek translations touched by the December consolidation, contents not checked | owner validates translations |
| docs/features | e127364b7a 2026-12-08, 7 files | unverified | GPU runtime page claims to describe the current contract, docs/features/GPU_RUNTIME.md:11-13, but the claim was not verified against code | owner verifies each feature page |
| docs/github | 18a17c99ef 2026-10-12, 1 file | unverified | single profile page, contents not checked | owner validates |
| docs/governance | 207b9a2f4c 2026-10-14, 8 files | current | topic registry present at the pinned commit, docs/governance/topic-registry.v1.json, and referenced as source of truth by file headers across the tree | none |
| docs/gpu | f818547e84 2026-10-27, 24 files | stale, needs owner | mixes July receipts with October notes, predating November parity and benchmark work | owner confirms or archives per file |
| docs/handoff | de5c4eea9c 2026-10-25, 51 files | stale, needs owner | dated handoff notes from 2026-07-07 to 2026-08-04, finished work by nature | owner archives per file, no bulk move made |
| docs/implementation | e127364b7a 2026-12-08, 32 files | stale, needs owner | self-host checklist is a tombstone for removed Cargo-era scripts, docs/implementation/SELFHOST_CHECKLIST.md:14 at pinned commit | owner archives tombstones, keeps live checklists |
| docs/internal | 331f015b2c 2026-12-05, 156 files | stale, needs owner | coordination and triage notes dated July and August 2026 | owner triages and archives |
| docs/kretikos | 18a17c99ef 2026-10-12, 1 file | stale, needs owner | single features page unvalidated since October, predating the November uniqueness-hedge pass e31b87b5d6 | owner hedges or validates claims |
| docs/ledger | 18a17c99ef 2026-10-12, 4 files | stale, needs owner | research ledger tables untouched since October, predating trains 5 through 9 | owner confirms or freezes |
| docs/llm | 85fc136ea4 2026-12-05, 3 files plus receipts | current | dated experiment records of late November with pinned model sources, nothing falsified at the pinned commit | none |
| docs/llm-guide | 0d9e28e95d 2026-12-12, 69 files | current | error catalog records E350 truncation refusal under decision 22 (docs/llm-guide/error-catalog.md:562) and E354 for Box-Kite tiers (docs/llm-guide/error-catalog.md:566) after the train 10 disambiguation | none |
| docs/ops | e127364b7a 2026-12-08, 5 files | stale, needs owner | seed-refresh recipe last validated 2026-08-18 while seed and gate machinery moved on; other runners unread | owner revalidates each recipe |
| docs/papers | 9e16204242 2026-10-26, 138 files | stale, needs owner | manuscripts untouched since October, predating ADR-032 amendment A1 and December formal work | owner confirms or freezes |
| docs/planning | e0eb7ac437 2026-12-05, 3 files | stale, needs owner | action plans dated 2026-08-20 to 2026-10-24, superseded by train procedure | owner closes or archives |
| docs/plans | ad7fd77d00 2026-10-29, 159 files | stale, needs owner | dated October execution logs, finished work by nature | owner archives |
| docs/ppcr | 18a17c99ef 2026-10-12, 3 files | stale, needs owner | claims ledger unvalidated since October | owner validates or freezes |
| docs/preprint | 18a17c99ef 2026-10-12, 3 files | stale, needs owner | combination-evidence notes untouched since October | owner confirms or moves to evidence |
| docs/process | c8ecd7a8bc 2026-12-09, 1 file | current | train procedure matches the enforced gen2 merge lane and the pinned train 9 merge | none |
| docs/proofs | 921d763b08 2026-04-12, 2 files | stale, needs owner | April Lean files from an older generation, while formal work has since moved on | owner confirms against the formal directory |
| docs/proposals | 0847e4be43 2026-12-05, 7 files | stale, needs owner | proposals dated 2026-07-12 to 2026-10-22 await accept or reject decisions | owner decides each proposal then archives |
| docs/qnn | 594f9488fe 2026-10-28, 10 files | stale, needs owner | last touched by the October QNN cleanup, unvalidated since | owner validates |
| docs/recognition | 152aeccbf8 2026-11-10, 5 files | unverified | package registry pages with validation tooling, contents not checked | owner validates |
| docs/research | e127364b7a 2026-12-08, 537 files | stale, needs owner | very large directory mixing dated reviews with newer items, not triaged | owner triages by topic |
| docs/reviews | 18a17c99ef 2026-10-12, 10 files | stale, needs owner | paper reviewer notes untouched since October | owner closes or archives |
| docs/rfc | 331f015b2c 2026-12-05, 1 file | unverified | committee review touched by the December consolidation, contents not checked | owner validates |
| docs/rfcs | 331f015b2c 2026-12-05, 1 file | unverified | regions proposal touched by the December consolidation, contents not checked | owner validates |
| docs/roadmap | e31b87b5d6 2026-11-16, 6 files | stale, needs owner | includes a Q2 milestone document still present in December | owner refreshes or archives |
| docs/scientist | b7a6074a22 2026-10-18, 3 files | stale, needs owner | intake pages predate later intake gating work of mid-October | owner validates |
| docs/serious-language | 9a2e72d454 2026-10-28, 12 files | stale, needs owner | maturity snapshot carries an operational check of 2026-05-11, docs/serious-language/compiler-maturity-snapshot.md:12 | owner refreshes the snapshot |
| docs/spec | e127364b7a 2026-12-08, 44 files | stale, needs owner | language specification baselined to mid-October, docs/spec/LANGUAGE_SPECIFICATION.md:13-19, predating amendment A1 and later trains | owner re-baselines the specification |
| docs/status | 18a17c99ef 2026-10-12, 1 file | stale, needs owner | single proof pointer from October, many trains landed since | owner refreshes |
| docs/stdlib | d90c46177e 2026-12-10, 5 files total | current | API reference is generated by scripts/build/gen_stdlib_api_md.sh, present at the pinned commit, with a December honesty fix; 4 top-level markdown files plus linalg/BLAS_FFI.md | none |
| docs/superpowers | c0b9a60437 2026-12-09, 64 files | stale, needs owner | mostly July-to-October plans beside one current December boundary item | owner archives old plans, keeps the December item |
| docs/theory | 18a17c99ef 2026-10-12, 1 file | stale, needs owner | single monotonicity note unvalidated since October, predating amendment A1 | owner validates against ADR-032 |
| docs/training | cbc6154d67 2026-10-27, 23 files | stale, needs owner | exercise set untouched since October, predating the December command-form change e127364b7a | owner re-runs the exercises |
| docs/tutorials | 40794dd570 2026-10-27, 3 files | stale, needs owner | three tutorial pages untouched since October | owner re-runs against the current compiler |
| docs/vision | 18a17c99ef 2026-10-12, 1 file | stale, needs owner | July roadmap note, aspirational and unvalidated | owner confirms or archives |
| docs/website | b7a6074a22 2026-10-18, 4 files | stale, needs owner | intake and surface reviews dated 2026-10-17 to 2026-10-18 | owner closes or confirms |

## Moves performed in this change

- docs/MIGRATION_2026_03_16.md moved to docs/archived/MIGRATION_2026_03_16.md with a stub at the old path. The stub body points only at the archived copy, since this inventory rates the candidate replacement pages stale.
- docs/MIGRATION_GUIDE.md moved to docs/archived/MIGRATION_GUIDE.md with a stub at the old path, same reasoning.
- Archived copies carry archived registry metadata and a visible Docs status note, matching the docs/archived convention.
- No other files were moved. Directories marked stale-needs-owner stay in place for their owners to triage.

## Open TODOs for owners

- Area A/B: rewrite the listed user guides, reference, and status pages; note docs/STATUS.md does not exist in the tree.
- Spec owner: re-baseline docs/spec/LANGUAGE_SPECIFICATION.md past ADR-032 amendment A1 and trains 8 and 9.
- Release owner: fix the ADR-015 reference in docs/RELEASE_POLICY.md and revalidate versioning claims.
- Testing owner: rewrite docs/TESTING.md around the bin/souc entrypoint or archive it.
- Language owner: unify the function-signature syntax in docs/sounio_vs_python.md with pinned examples/hello.sio:3.
- Validation owner: update docs/VALIDATION_INTEGRATION_SUMMARY.md to existing gates or archive it.
- Competitive-position owner: refresh or archive the April 2026 sections of docs/COMPETITIVE_POSITION_2026.md.
- Directory owners: triage every row marked stale-needs-owner or unverified above, starting with research, plans, internal, and papers.
- Governance owner: docs/governance/DOCS_CONVENTIONS.md:53 still lists docs/MIGRATION_GUIDE.md as the version upgrade guide; update the entry to the archived path or a replacement.
- CI fixtures owner: scripts/ci/fixtures/backend_claim_historical.txt:8 still lists the old stub path docs/MIGRATION_2026_03_16.md; update it to docs/archived/MIGRATION_2026_03_16.md.
