Fixed the MCP `tools/call` error mapping (this corrects the error-mapping
sentence in `mcp-dual-era-protocol.added.md`): a well-formed call whose
arguments violate the advertised `inputSchema` is a recoverable tool error —
`isError: true` with the diagnostic, no tool invocation, and no
`structuredContent` — in both the 2026-07-28 and 2025-11-25 eras, instead of
JSON-RPC `-32602`. `-32602` is now reserved for outer protocol problems
(malformed request, non-string tool name, unknown tool) and `-32601` for
unknown methods. Modern error results carry `resultType: complete`; legacy
results keep their shape.
