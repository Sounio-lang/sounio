`formal/lean4/SounioForceFieldComplex.lean` states in Lean what
`molecular::forcefield_models::system_covering` decides: the declared force-field
sets form a simplicial complex with no join, and `system_covering` accepts a mask
exactly when its site types lie inside one declared set (negative masks and bits
outside 0..11 refused), citing the first such model. The theorems are in the
`formal/lean4` axiom report; `scripts/ci/ff_complex_lean_correspondence_gate.sh`
checks that the Lean transcription has the masks, models and order of the `.sio`.
