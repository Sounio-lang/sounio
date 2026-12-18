<!-- docs:meta
topic_id: repo.docs.guide.check-sounio-guide
authority: repo_only
audience: users
last_validated: unvalidated
validated_by: none
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.guide.check-sounio-guide
-->

# Sounio Code Linter and Check Guide

To validate `.sio` files against Sounio syntax and compiler rules at commit `faa353fb53626fba3c6ee585a7a82ea5dd52f205`, use the compiler directly and the repository linter [`scripts/dev/sounio-lint.py`](../../scripts/dev/sounio-lint.py) (note: the older `./check_sounio.sh` script referenced in earlier drafts is not present in the repository).

## Commands

```bash
# Type-check with Madaros (authoritative compiler check)
./bin/souc check path/to/file.sio

# Lint one file for common Rust-isms (legacy regex heuristics; pair with ./bin/souc check,
# since sounio-lint.py flags valid Madaros `[T; N]`, `fn<T>`, and `impl` syntax)
python3 scripts/dev/sounio-lint.py --errors-only path/to/file.sio

# Auto-fix supported lint patterns on one file
make lint-fix FILE=path/to/file.sio
```

## What to Check

- Exclusive references use `&!T` rather than `&mut T` (`E287`).
- Mutable locals use `var` rather than `let mut` (`E040`, `self-hosted/parser/stmts.sio:302`).
- Functions declare required effects in `with ...` (`E035`, `E170`, `E236`).
- `knight(name, lo, hi, identity: ...)` declares `identity: quantity` or `identity: occurrence(author("label"))` (`E335`, `E337`).
- See [Compiler Diagnostics Reference](../reference/diagnostics.md) and [Language Tutorial](tutorial.md) for all compiler checks.
