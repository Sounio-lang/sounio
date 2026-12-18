# Speculative prediction at sample 16

Freeze before evaluating synthetic panels 188–251. Retain the frozen
Late15 gate and the common eligibility budget. At 15 save the
conservative forecast components, deliver the speculative forecast for
16, then observe y16. Accept only on a strict reduction in absolute
innovation. On ties or worse errors restore the conservative predictor
inputs, apply the Fixed16 update and charge the actual delivered loss.
No retraining or threshold selection. Compare with Fixed16 and Late15.

For B return and novel C use the prior matched Fixed16 histories and
identical futures. Report pooled first-250 RMSE, feasible regret, ES95
of regret and ES95 of positive excess RMSE versus Fixed16. Include all
crossings by 16 and show triggered events separately. Primary tail
comparison uses C crossings. Bootstrap whole paired streams 10,000 times
(seed 41812), recomputing tails. Include fractional boundary mass.
Decompose excess SSE exactly into sample 16 and samples 17–250. For
the same worst 5% by positive excess RMSE, divide both signed terms by
250 times the sum of policy and reference RMSE to obtain additive RMSE
contributions. Compare the original Late15 tail with its replay under
Spec and with the newly ranked Spec tail. Attribute zero to non-losses.
Do not offset a paid forecast error by undoing it in the score.

## Replay on the L4

From the root with a rebuilt Madaros in MADAROS and the [risk64](../risk64/)
build as input, use these commands. The Sounio host reuses the dynamic
benchmark helpers. The C++ reference and instrumented PTX are generated
from the frozen CPU and PTX sources, with no training. A different
absolute build path can change the host diagnostic strings and ELF hash.
Verify the PTX hashes before running. For a different toolchain, keep
that run's manifest with its own report script.

```bash
p=$PWD/scripts/benchmarks/pireus_lift_l4/dynamic/bellman/spec15
d=$(mktemp -d)
bash "$p/build.sh" /tmp/risk64 "$d"
cd "$d"
bash prepare.sh | tee prep.log
cache=$(awk 'NR==1{print $2}' prep.log)
bash submit.sh "$cache" | tee final.log
job=$(sed -n 's/^JOB=//p' final.log)
slurm-live srun -p cpu-hpc -w gpuorangefs-r770-proxmox -n1 -c1 --mem=512M -t 5 -D /tmp base64 "$cache/run-$job/held.gz" | base64 -d >held.gz
```

The archived report uses the original manifest. Capturing the forecast
after shadow restoration in the initial instrumentation led to a trace
mismatch. The final emitter records the forecast before validation.
The validator cannot edit the delivered forecast. On rejection, the
shared raw lags and sufficient statistics already reflect sample 16.
Restore the shadow base, velocity and fast correction before updating
the error-dependent controller. Refit through 16 with the existing
integer solver, keeping the speculative charge in the SSE accumulator.

The audit includes the 17 live state fields at the boundary after 16,
the predictor coefficients, choice, freshness flag and three gate
counters, and all 250 predictions. Compare all 274 words on device
against the CPU trace, plus 32 standard audit fields (repurposing
diagnostic slots) and the 17 final live words. The CPU oracle also
replays Fixed16 for each speculative trigger. On rejection the entire
trace except prediction 16 and the final state must exactly match.
The input snapshots are identical for each replay. No equality of
paid SSE is required at rollback.

Each block starts with the same crossing rows as the parent benchmark
then three 16,192-row score tables in Fixed16, Late, Spec order.
Columns are seed, window, final decision, first-250 SSE, first-15 SSE,
paid squared error at 16, conservative squared error at 16, and action
(0 inactive, 1 kept, −1 rolled back). The caller uses the original
Fixed16 CPU reference to supply histories and forced-age labels.
