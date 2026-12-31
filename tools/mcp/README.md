# Sounio MCP Server

`sounio-mcp-server` exposes the checked Sounio compiler to agentic tools over
local Model Context Protocol stdio transport. It is intentionally local-only:
no HTTP transport, no OAuth, no token handling, and no remote execution path.

## Install

```bash
pip install -e tools/mcp
python -m sounio_mcp.server --transport stdio
```

Claude Code:

```bash
claude mcp add sounio -- python -m sounio_mcp.server
```

The server resolves `souc` through `scripts/lib/resolve_souc.sh`, which in this
checkout resolves to the checked self-hosted launcher (`bin/souc` on supported
hosts). The server rejects source paths outside `/workspace/sounio`.

Tool calls return both MCP text content and `structuredContent`. The text content
keeps the prompt's shell examples simple; `structuredContent` lets typed MCP
clients consume the result without reparsing JSON text.

## Protocol compatibility

The stdio server is dual-era:

- **Modern MCP (`2026-07-28`)**: clients may probe `server/discover`, then send
  self-contained requests carrying the required
  `_meta["io.modelcontextprotocol/protocolVersion"]` and
  `_meta["io.modelcontextprotocol/clientCapabilities"]` fields
  (`clientInfo` is optional but must be an object with string `name` and
  `version` when supplied). There is no
  initialization handshake.
- **Legacy MCP (`2025-11-25`)**: clients may continue to call `initialize` and
  use the handshake-based flow. `_meta` without modern protocol keys — for
  example a bare `progressToken` — stays on the legacy path.

`server/discover` reports both supported revisions. Unsupported modern versions
receive `UnsupportedProtocolVersionError` (`-32022`) with the supported list.
Every tool descriptor includes JSON Schema 2020-12 `inputSchema` and
`outputSchema`; `tools/call` arguments are validated against the advertised
`inputSchema` for both eras — the schemas are era-independent, so a
schema-validating client and a direct wire client observe the same acceptance
decision. A well-formed `tools/call` whose arguments violate the advertised
`inputSchema` is a recoverable tool error, not a protocol error: it returns
`isError: true` with the diagnostic in text content and no tool invocation
(`structuredContent` is omitted on that path; modern results carry
`resultType: complete`). Only outer protocol problems receive JSON-RPC codes:
`-32602` for a malformed request envelope (including a non-object `arguments`
container or a non-string tool name) or an unknown tool, and `-32601` for an
unknown method. Tool execution failures use `isError: true`. Modern `ping`
returns `resultType: complete`.

Modern list/read results carry the 2026-07-28 cache contract: `ttlMs: 0` (no
freshness promise) with `cacheScope: public` for the static listings
(`tools/list`, `resources/list`, `resources/templates/list`) and
`cacheScope: private` for `resources/read`. Legacy results are unchanged.
Omitted optional tool arguments keep their defaults, but an explicit JSON
`null` is not an omission: it is rejected as a recoverable tool error for
every non-nullable typed argument. Integral floats such as `timeout_sec: 45.0` satisfy integer
fields and are normalized, preserving the requested value. When `sounio_check`
cannot resolve its source path, the error result still carries the full output
shape and a shared-schema-valid `diagnostic_envelope` (a best-effort `file://`
URI of the requested path and normalized diagnostic records).

## Tools

### `sounio_check`

Type-checks a `.sio` file and returns diagnostics normalised from
`souc check --json`.

Example:

```json
{
  "source_path": "tests/fixtures/broken_dose.sio"
}
```

The response includes two diagnostic views:

- `diagnostics`: agent-friendly records with string severity, one-based
  `line`/`column`, spans, related notes, and warnings.
- `diagnostic_envelope`: the CC-1/CC-2 shared `sounio.diagnostic.v1` envelope
  validated against `tools/shared/diagnostic_schema.json`.

### `sounio_compile`

Runs `sounio_check`, then compiles a valid file to a local artefact.

Example:

```json
{
  "source_path": "examples/hello.sio",
  "target": "elf",
  "optimization": "default"
}
```

Targets are accepted as `elf`, `macho`, `ptx`, `metal`, or `wasm`. The current
checked launcher is strongest for host-native ELF; other targets are passed
through to the compiler target flag and reported honestly if unsupported.

### `sounio_run`

Runs `souc run`, captures stdout/stderr/exit code, and reports `compile_error`,
`runtime_error`, `timeout`, or `ok`.

Example:

```json
{
  "source_path": "examples/hello.sio",
  "args": [],
  "timeout_sec": 30
}
```

Environment overrides are allowed only for non-sensitive keys. Keys containing
tokens, secrets, credentials, proxies, or auth material are rejected.

### `sounio_test`

Runs a Sounio test directory or file programmatically using the checked compiler.

Example:

```json
{
  "test_pattern": "tests/run-pass",
  "test_filter": "hello"
}
```

The test runner understands the existing `//@ run-pass`, `//@ compile-fail`,
`//@ check-only`, `//@ expect-stdout`, `//@ expect-stdout-contains`,
`//@ error-pattern`, and `//@ ignore` annotations.

## Resources

- `sounio://stdlib/{module}` returns stdlib README/source context.
- `sounio://errors/{error_code}` returns compiler error explanations traced to
  current compiler source or committed compile-failure evidence.

Examples:

```text
sounio://stdlib/stats
sounio://stdlib/clinical
sounio://errors/E070
```

## Error -> Fix Loop

The loop is deliberately thin:

1. Agent writes or edits a `.sio` file.
2. Agent calls `sounio_check`.
3. Diagnostics are injected into the next prompt.
4. Agent revises the file.
5. Agent repeats until diagnostics are empty or the iteration budget is reached.

The reproducible local demonstration is:

```bash
PYTHONPATH=tools/mcp python3 tools/mcp/examples/llmloop_recipe.py \
  --fixtures 'tests/fixtures/broken/*.sio' \
  --max-iter 10 \
  --seed 1729
```

Current fixture benchmark:

- fixtures: 20
- agent model: `deterministic-fixture-agent-v0.1`
- seed: `1729`
- convergence rate: `1.0`
- average iterations: `1.0`

This is a local recipe for the LLMloop pattern, not a claim about a hosted model.
It exists so Claude Code, Cursor, ChatGPT via MCP, and CLI agents can close the
same check/fix/re-check loop using the real Sounio compiler.

## Cross-Agent Use

- CC-1 owns `tools/shared/diagnostic_schema.json`; MCP consumes the same
  `souc check --json` shape and keeps the LSP-compatible `range` fields.
- Cx-1 should use `sounio_check` as the canonical validation method for generated
  dataset examples.
- Cx-2 can use `sounio_run` as the HumanEval/MultiPL-E execution harness once
  translated `.sio` files are produced.

## Quality Notes

- No compiler binary is modified.
- No remote MCP transport is implemented.
- Error catalogue entries are trace-backed; unknown codes return an explicit
  "not promoted yet" resource instead of invented explanations.
- The checked launcher's `compile` compatibility mode may exit zero even when an
  artefact is not emitted, so `sounio_compile` verifies output existence.
- The focused Python gate covers direct tools, schema validation, one-shot
  JSON-RPC, and an actual `mcp` Python SDK client session over stdio.
