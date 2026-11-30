New Lean module `formal/lean4/det/Det/Binary32.lean`: an executable bit-level
binary32 model (round-to-nearest-even, DAZ, FTZ, canonical NaN) for the
add/sub/mul/fma contract primitives of `f32@Det`, with proved field round
trips, RNE remainder/tie/nearest theorems, commutativity, and the
`det_agree` corollary at this concrete reference. New gate
`scripts/ci/binary32_det_silicon_gate.sh` (Lean Proofs job) checks the model
bit for bit against x86 FTZ/DAZ silicon on adversarial vectors and requires
the beforeRounding tininess control to fail on the boundary class only.
