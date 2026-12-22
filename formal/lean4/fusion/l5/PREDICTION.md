# Step 1a prediction

Before deriving a bound or running the estimator or proof, I expect to certify sequential fusion and correction when intermediate ranges are finite and denominators are separated from zero. I expect the joint path to be the most likely to lack a useful finite certificate for ill-conditioned inputs. On well-scaled cases I expect conservative bounds of several to tens of times a nonzero actual error. Around cancellation, switches, or nearly singular inputs I expect arbitrarily loose bounds or an unavailable certificate. Exact results may still receive positive widths.

# C++23 port prediction (before execution)

Using the same binary64 operations, the same fixture constants, and a compatible
MT19937 generator with the same 53-bit draws, I expect these existing table rows
to match bit for bit: endpoint, direct, large-w, near-proportional, switch,
tie-distinct, tie-duplicate, correction, zero variance, diagonal, rotated,
ill-conditioned, near singular, overflow, underflow, and nested signed weights.
I also expect the seeded rational loop to reproduce its 1000 inputs and pass all
checks. Any differing output or input will be recorded as an anomaly without
changing the implementation to fit the receipt.
