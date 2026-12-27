The Sounio MCP stdio server is now dual-era. Modern `2026-07-28` clients can
call `server/discover`, then send self-contained requests with the required
per-request `_meta` protocol version and client capabilities (client identity
is optional); there is no initialization handshake. Legacy `2025-11-25`
clients retain the existing `initialize` flow, and legacy `_meta` such as a
bare `progressToken` stays on the legacy path.

Unsupported modern revisions receive `UnsupportedProtocolVersionError`
(`-32022`) with the supported list. Tool descriptors now publish JSON Schema
2020-12 `inputSchema` and `outputSchema`; `tools/call` arguments are validated
against the advertised `inputSchema` for both eras. A well-formed call whose
arguments fail that schema is a recoverable tool error: it returns
`isError: true` with the diagnostic and no invocation, while only outer
protocol problems receive `-32602` (malformed request, unknown tool) and
`-32601` (unknown method). `sounio_run` / `sounio_compile` execution failures
return `isError: true`, and a nonzero compile exit is always an error even
when a partial artefact exists.

Review follow-up hardened the dual-era contract: `clientInfo: null` is
distinguished from an omitted key and rejected; modern `tools/list`,
`resources/list`, `resources/templates/list`, and `resources/read` results now
carry `ttlMs: 0` and `cacheScope` (public listings, private reads); explicit
JSON nulls are rejected for all non-nullable typed tool arguments while
omitted keys keep their defaults; integral floats such as `timeout_sec: 45.0`
are accepted and normalized to the requested integer; and the `sounio_check`
source-resolution error path now emits a shared-schema-valid
`diagnostic_envelope` (best-effort `file://` URI of the requested path,
normalized diagnostic records), validated against
`tools/shared/diagnostic_schema.json`.
