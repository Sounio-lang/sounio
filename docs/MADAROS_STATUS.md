<!-- docs:meta
topic_id: repo.docs.madaros-status
authority: repo_only
audience: users
last_validated: 2026-12-12
validated_by: Demetrios Chiuratto Agourakis
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.madaros-status
-->

# Madaros Status

Current language and compiler guarantees are maintained in [`docs/STATUS.md`](STATUS.md).

Madaros is **green on `origin/main`**: `bin/souc` routes to Madaros by default, resolving a local `artifacts/self-hosted/madaros` build (`make build-madaros` / `make madaros-full-gate`) ahead of the materialized prebuilt `bin/madaros-linux-x86_64` (contract check: `scripts/ci/madaros_operational_contract_gate.sh`). Because local builds take precedence over the committed prebuilt, stale raw `artifacts/self-hosted/madaros` binaries are **not** evidence against current `origin/main` (`bin/souc:103-128`).
