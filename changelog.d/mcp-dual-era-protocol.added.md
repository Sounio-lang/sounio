The Sounio MCP stdio server is now dual-era. Modern `2026-07-28` clients can
call `server/discover`, then send self-contained requests with the required
per-request `_meta` protocol version and client capabilities (client identity
is optional); there is no initialization handshake. Legacy `2025-11-25`
clients retain the existing `initialize` flow, and legacy `_meta` such as a
bare `progressToken` stays on the legacy path.

Unsupported modern revisions receive `UnsupportedProtocolVersionError`
(`-32022`) with the supported list. Tool descriptors now publish JSON Schema
2020-12 `inputSchema` and `outputSchema`; `tools/call` arguments are validated
against the advertised `inputSchema` for both eras, so malformed arguments
receive `-32602` without invoking the tool and unknown methods receive
`-32601`. `sounio_run` / `sounio_compile` execution failures return
`isError: true`, and a nonzero compile exit is always an error even when a
partial artefact exists.
