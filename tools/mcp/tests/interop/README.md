# Third-party client interoperability smoke test

`modern_client_smoke.py` drives a **real third-party MCP client SDK**
(Python `mcp` >= 2.0) against the Sounio stdio server, covering the disclosed
follow-up from the dual-era integration handoff: the main test suite validates
the wire contract through raw JSON-RPC probes, while this probe proves the
contract end-to-end through an independent client implementation.

It is deliberately **not** part of the default pytest suite: the server's own
tests pin `mcp` < 2, while this probe requires `mcp` >= 2. Run it in two
separate environments.

## Witnesses

- modern `server/discover` returns both supported revisions and
  `resultType: complete`;
- `tools/list` exposes all four tools with JSON Schema input/output schemas;
- a known-good `sounio_check` call (positive control, through the same
  session) returns `structuredContent` with `valid: true` and `returncode: 0`,
  proving the compiler actually ran — a wrapper that exits non-zero without a
  compiler verdict (for example exit 127) reports the same valid=False with a
  positive return code on the broken fixture, so the negative witness alone
  cannot exclude that setup failure;
- a valid `sounio_check` call returns `structuredContent` (valid=False on the
  broken fixture) with a positive integer compiler return code — a setup
  failure (unresolvable source or missing prebuilt) reports the same
  valid=False but `returncode: None`, and must not pass;
- a well-formed call whose arguments violate the advertised `inputSchema`
  returns `isError: true` with a diagnostic and no `structuredContent` — a
  recoverable tool error, not a protocol error — in both eras;
- an unknown tool still raises JSON-RPC `-32602`;
- legacy `initialize` still negotiates `2025-11-25`.

## Run

```bash
# One-time, two client/server environments (versions pinned for reproducibility).
python3 -m pip install --target /tmp/mcp-v2 'mcp==2.4.0'
python3 -m pip install --target /tmp/mcp-v1 'mcp>=1.12.4,<2.0' 'jsonschema>=4.22'

# The probe needs the committed prebuilt for the compiler-backed call.
bash scripts/lib/materialize_madaros_prebuilt.sh

# Client environment: mcp>=2. Server environment: the repo's pinned mcp<2.
SOUNIO_MCP_SERVER_PYTHONPATH=/tmp/mcp-v1:$PWD/tools/mcp \
PYTHONPATH=/tmp/mcp-v2 \
python3 tools/mcp/tests/interop/modern_client_smoke.py
```

Expected final line:

```text
INTEROP_SMOKE_PASS: third-party mcp>=2 client confirms dual-era contract
```

`SOUNIO_MCP_SERVER_PYTHONPATH` is the PYTHONPATH given to the server
subprocess (its own pinned `mcp` < 2 plus `tools/mcp`). The probe itself runs
under `mcp` >= 2. Any failure raises an assertion with the offending response.

Last validated 2026-12-22 with `mcp` 2.4.0 on the head carrying the dual-era
server and the tool-error mapping fix (#3963 + follow-up #4000).
