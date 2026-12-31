Madaros now reports E445 for direct `require_exact` calls on tracked hardware
observations. Use `silicon_claim_exact` with three replicas, a separate
reference accumulator and inline conditioning on the same vote. Handle
`false` before relying on a corrected packet for an exact result.
