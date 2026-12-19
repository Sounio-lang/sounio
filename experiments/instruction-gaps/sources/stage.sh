#!/bin/bash
# Stage the two immutable source dependencies, from a checkout containing both pins.
set -eu
out=${1:?supply the instruction-gaps archive directory}
git archive 6fb4dc18fe83781cf4c9a297622b3043be05c914 stdlib tests/llm/llm_v2_61440_audit.sio > "$out/../.gaps-source.tar"
git archive 044d12d8ccd51f9479b3dbd52bd7c3074903700d formal/lean4/det > "$out/../.gaps-lean.tar"
