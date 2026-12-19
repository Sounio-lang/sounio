# Pre-run prediction, 2026-12-19 UTC

For scalar x86 DIVSS with FTZ+DAZ and masked exceptions I predict signed zero on every separating quotient. For NVIDIA div.rn.ftz.f32 I predict the signed smallest normal on those same rows. My GPU prediction assumes the final FTZ conversion sees an already-rounded binary32 result. The coordinator predicts signed zero on both devices.

With flushing disabled I expect both devices to return the signed smallest normal on the separating rows. I expect all modes to preserve exact smallest-normal results from normal operands. I expect sqrt of the smallest normal to return 20000000 in every mode, and sqrt of its positive subnormal predecessor to give zero only in flushing modes. All predictions assume round-to-nearest, ties-to-even.
