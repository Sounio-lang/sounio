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
claude --mcp-server sounio=python:-m:sounio_mcp.server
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
  `_meta["io.modelcontextprotocol/protocolVersion"]`, `clientInfo`, and
  `clientCapabilities` fields. There is no initialization handshake.
- **Legacy MCP (`2025-11-25`)**: clients may continue to call `initialize` and
  use the handshake-based flow.

`server/discover` reports both supported revisions. Unsupported modern versions
receive `UnsupportedProtocolVersionError` (`-32022`) with the supported list.
Every tool descriptor includes JSON Schema 2020-12 `inputSchema` and
`outputSchema`; tool execution failures use `isError: true`, while malformed
requests remain JSON-RPC errors.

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
  "test_pattern": "tests/fixtures/broken",
  "test_filter": "broken_dose"
}
```

The result reports `total`, `passed`, `failed`, `skipped`, and the failing test
records.

## Error reporting

The diagnostic view normalises compiler JSON and legacy compiler text into
`sounio.diagnostic.v1`. The MCP server keeps subprocess timeouts and exit codes
separate from diagnostic severity, and refuses source paths outside the
workspace.

## Resources

- `sounio://stdlib/{module}` returns stdlib Markdown documentation or source.
- `sounio://errors/{error_code}` returns the compiler error catalogue entry.

## Security

The server is local-only by design. It does not expose HTTP, authorization,
token handling, remote execution, or arbitrary environment propagation.
Sensitive-looking environment keys are refused for `sounio_run` overrides.
Subprocesses run with bounded timeouts and a restricted environment.

## Error-fix loop recipe

`examples/llmloop_recipe.py` is a deterministic benchmark of the agent loop:
broken fixtures are checked, revised, and re-checked without network access or
model credentials.
