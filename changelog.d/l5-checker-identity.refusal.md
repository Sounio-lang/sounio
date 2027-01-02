Madaros now rejects proven partial overlap in `fuse_seq` (E446) and
proven nonlinear reuse of an observation without first-order opt-in (E447).
Possible overlap still goes to the runtime check. First-order fusion and
derived readings retain the selection, group, clock and hardware checks.
