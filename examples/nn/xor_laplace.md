# XOR with local Gaussian weight uncertainty

Run from the repository root with the committed Linux Madaros prebuilt.

```bash
export SOUNIO_STDLIB_PATH="$PWD/stdlib" SOUC_BIN="$PWD/bin/souc"
export SOUNIO_REQUIRE_COMMITTED_MADAROS=1 SOUNIO_MADAROS_AVAILABLE=1
source scripts/lib/resolve_souc.sh
"$SOUC_BIN" run examples/nn/xor_laplace_demo.sio
bash scripts/run_sio_test_suite.sh --filter-exact test_xor_laplace.sio
```

The 2–4–1 model starts from the deterministic MSE fit in `epistemic_xor`.
The four rows contribute one Bernoulli likelihood term each. The prior is
independent N(0, 20²) on all 17 weights and biases. This broad prior was
chosen to allow large sigmoid logits with only four labels. It is a
modeling assumption. Different priors can change the mode and curvature.

The new objective is the sum of negative log probabilities of the correct
labels plus 0.00125 times the squared parameter norm. Newton steps use
backtracking and temporary damping. The accepted local mode must have
gradient norm below 1e-8 and positive definite **undamped** Hessian H.
Central differences of analytic gradients approximate H with step 1e-4.
For H = L Lᵀ, B = L⁻ᵀ and Σ = B Bᵀ. The diagonal baseline uses the same
mode and marginal deviations sqrt(Σᵢᵢ) in the original Knowledge path.

## Reading the demo

- MAP is the sigmoid output at one local mode.
- Diagonal and full report first-order standard uncertainties with the
  off-diagonal entries removed or retained, respectively. The full result
  uses sqrt(J Σ Jᵀ). Neither number is a confidence interval.
- For 100000 draws (seed 12345), linear_MC measures the spread of J B z,
  where z has independent standard normal components. MC_mean and MC_sd
  use the nonlinear network at the same draws θ + B z. correct_fraction
  counts agreement with each training label at threshold 0.5.
- The small-scale regression uses 0.001 B z as a separate diagnostic.
  The full-scale comparison always uses the original B.

With this diffuse local Gaussian the sigmoid often saturates. Its nonlinear
spread differs markedly from the delta method even when linear_MC agrees.
Sampling the Gaussian checks propagation conditional on that approximation.
It cannot establish that the Gaussian describes the actual multimodal
posterior. The reported spread excludes additional Bernoulli label noise.
