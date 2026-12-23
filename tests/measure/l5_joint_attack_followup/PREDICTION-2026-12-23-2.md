# L5 joint attack follow-up prediction 2 — 2026-12-23

Status: PREDICTION, written before measuring the bounded-pruning revision.
Baseline remains cleanup head `f7d35f05f72f3a5929a8e8691df5169ce764e4d9`.

The revision keeps the derived `gamma_m` reconstruction bound only as a
capacity filter for a source whose reconstructed amplitude is at or below the
forward-error bound. Its squared amplitude is transferred to the independent
residual lower bound instead of being discarded. Exact zero amplitudes remain
zero; a finite nonzero amplitude above the bound remains a tracked source.

Prediction: the joint-capacity witnesses retain their three representable
sources and pass unchanged; F2 retains strictly positive uncertainty; and the
near-identical, hard, and ordinary-family criteria remain unchanged from the
first prediction. A purely shared exact cancellation remains zero because its
amplitude is exactly zero, while the small real F2 contribution remains
positive through the residual lower bound.
