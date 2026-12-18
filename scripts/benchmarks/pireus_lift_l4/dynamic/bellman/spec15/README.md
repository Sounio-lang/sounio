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
