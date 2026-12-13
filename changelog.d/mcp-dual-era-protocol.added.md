The Sounio MCP stdio server is now dual-era. Modern `2026-07-28` clients can
call `server/discover`, then send self-contained requests with the required
per-request `_meta` protocol version, client information, and capabilities;
there is no initialization handshake. Legacy `2025-11-25` clients retain the
existing `initialize` flow.

Unsupported modern revisions receive `UnsupportedProtocolVersionError`
(`-32022`) with the supported list. Tool descriptors now publish JSON Schema
2020-12 `inputSchema` and `outputSchema`, and `sounio_run` / `sounio_compile`
execution failures return `isError: true` while malformed requests stay
JSON-RPC protocol errors.
