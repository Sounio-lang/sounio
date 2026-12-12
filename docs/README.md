<!-- docs:meta
topic_id: repo.frontdoor.docs-index
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: Demetrios Chiuratto Agourakis
source_of_truth: docs/governance/topic-registry.v1.json#repo.frontdoor.docs-index
-->

# Sounio Documentation

**Ελληνικά:** [εγκατάσταση, εφαρμογές, ανάπτυξη, LLM και συνεισφορά](el/README.md).

> **Status: research language (pre-1.0).** APIs and semantics may change; not recommended for production use. Start with [`STATUS.md`](STATUS.md) for what Sounio guarantees on `main` today and [`compiler/KNOWN_LIMITATIONS.md`](compiler/KNOWN_LIMITATIONS.md) for open limits.

## Current status and front door

- [What Sounio guarantees today (`STATUS.md`)](STATUS.md) — capability-by-capability guarantees, `path:line` evidence, fixtures, ADRs, and planned work
- [Verified front-door snippets (`snippets/front-door/`)](snippets/front-door/) — positive and refusal `.sio` witnesses checked under Madaros
- [Known compiler limitations (`compiler/KNOWN_LIMITATIONS.md`)](compiler/KNOWN_LIMITATIONS.md) — open defect ledger scoped by engine
- [Madaros operational pointer (`MADAROS_STATUS.md`)](MADAROS_STATUS.md) — default engine resolution and stale-binary note
- [LLM context map (`../llms.txt`)](../llms.txt) — concise map for language models

## User guides (`docs/guide/`)

- [User guides directory (`guide/`)](guide/)
- [Installation (`../INSTALL.md`)](../INSTALL.md) · [macOS `arm64` build guide (`compiler/MADAROS_MACOS_ARM64.md`)](compiler/MADAROS_MACOS_ARM64.md)
- [Getting started (`guide/getting-started.md`)](guide/getting-started.md)
- [Tutorial (`guide/tutorial.md`)](guide/tutorial.md)
- [Programming guide (`guide/programming.md`)](guide/programming.md)
- [Minimum viable Sounio (`guide/MINIMUM_VIABLE_SOUNIO.md`)](guide/MINIMUM_VIABLE_SOUNIO.md)
- [Style guide (`guide/SOUNIO_STYLE_GUIDE.md`)](guide/SOUNIO_STYLE_GUIDE.md) · [Gotchas (`guide/SOUNIO_GOTCHAS.md`)](guide/SOUNIO_GOTCHAS.md)
- [LLM programming guides (`llm-guide/README.md`)](llm-guide/README.md) · [English (`guide/LLM_PROGRAMMING_GUIDE.md`)](guide/LLM_PROGRAMMING_GUIDE.md) · [Português (`guide/LLM_PROGRAMMING_GUIDE_PT.md`)](guide/LLM_PROGRAMMING_GUIDE_PT.md) · [Ελληνικά (`guide/LLM_PROGRAMMING_GUIDE_EL.md`)](guide/LLM_PROGRAMMING_GUIDE_EL.md)

## Reference and diagnostics

- [LLM diagnostic repair catalog (`llm-guide/error-catalog.md`)](llm-guide/error-catalog.md) · [MCP error catalog (`../tools/mcp/sounio_mcp/errors_catalog.py`)](../tools/mcp/sounio_mcp/errors_catalog.py) · `print_error_message` in [`../self-hosted/check/check.sio`](../self-hosted/check/check.sio) (`line 27354`; full per-code reference `docs/reference/diagnostics.md` pending in [PR #3948](https://github.com/Sounio-lang/sounio/pull/3948))
- [Knowledge reference (`reference/KNOWLEDGE_REFERENCE.md`)](reference/KNOWLEDGE_REFERENCE.md) · [Epistemic API (`reference/EPISTEMIC_API.md`)](reference/EPISTEMIC_API.md)
- [Standard library reference (`stdlib/STDLIB_REFERENCE.md`)](stdlib/STDLIB_REFERENCE.md) · [Module organization (`stdlib/STDLIB_MODULE_ORGANIZATION.md`)](stdlib/STDLIB_MODULE_ORGANIZATION.md)

## Specification, decisions, and formal models

- [Language specification (`spec/LANGUAGE_SPECIFICATION.md`)](spec/LANGUAGE_SPECIFICATION.md) — October 2026 baseline (epistemic typed core updated by ADR-032 A1 and [`STATUS.md`](STATUS.md))
- [Sounio Core grammar and typing (`compiler/SC_GRAMMAR_AND_TYPING.md`)](compiler/SC_GRAMMAR_AND_TYPING.md)
- [Architecture Decision Records (`decisions/README.md`)](decisions/README.md) — 35 ADRs (`ADR-001` through `ADR-034` and `ADR-036`; `ADR-035` unassigned)
- [Lean Sounio Core model (`../formal/SCCore.lean`)](../formal/SCCore.lean) · [Formal axiom inventory (`../formal/AXIOM_INVENTORY.md`)](../formal/AXIOM_INVENTORY.md)

## Compiler, bootstrap, and contributor docs

- [Codebase overview (`codebase_overview.md`)](codebase_overview.md)
- [Compiler architecture overview (`compiler/COMPILER_ARCHITECTURE_OVERVIEW.md`)](compiler/COMPILER_ARCHITECTURE_OVERVIEW.md)
- [Bootstrap chain (`../bootstrap/README.md`)](../bootstrap/README.md) · [Sporos bootstrap root (`../bootstrap/roots/sporos/README.md`)](../bootstrap/roots/sporos/README.md)
- [Developer workflow (`contributor-guide/DEVELOPER_WORKFLOW.md`)](contributor-guide/DEVELOPER_WORKFLOW.md)
- [Docs authority matrix (`governance/DOCS_AUTHORITY_MATRIX.md`)](governance/DOCS_AUTHORITY_MATRIX.md) · [Docs acceptance report (`governance/DOCS_ACCEPTANCE_REPORT.md`)](governance/DOCS_ACCEPTANCE_REPORT.md)

## Historical and archived documents

Files under [`archived/`](archived/) and reports marked `authority: historical` (including retired Rust/LLVM/Cranelift notes under `architecture/`) are retained for lineage only. When any older document disagrees with [`STATUS.md`](STATUS.md) or `self-hosted/`, follow [`STATUS.md`](STATUS.md) and `./bin/souc check`.
