# P1 prediction, Codex lane, 2026-12-05

Corpus fixed at origin/main 8f11e8f485cb078c869f09fbeb20728660ef5bf8. Recorded before corpus elaboration, export or replay in this lane. Static inspection refines the model to three Lake packages with numerous library targets, including non-default targets. OmegaMathlib pins v4.29.0-rc2 and has no dependency manifest. Its compatibility with the common v4.33.0 instruments needs independent verification.

I expect seed proof elaboration to dominate replay. The supplied stage-1 reference is about 39 minutes and 45 GiB. This is a reference for that subset only.

| ID | Prediction and evaluation |
|---|---|
| P1.1 | Every exported declaration is accepted by k1, k2 and k3. Log each disagreement by declaration before attribution. Missing coverage leaves unanimity unestablished. |
| P1.2 | The transitive axiom set for each of stage1_oracle_exists_target, stage1_final_target, stage1_final_exit2_target, labels_sound and measured_sound equals {propext, Classical.choice, Quot.sound} under all three kernels. |
| P1.3 | For identical scope on matching resources, k3/k1 wall is in [1.2,2.0] and k2/k1 is in [0.5,2.0]. |
| P1.4 | Each completed replay fits in 96 GiB peak resident memory. |
| P1.5 | At least one individual seed proof times out when Nat acceleration is disabled on a kernel with a suitable switch. Use a 30-minute paired limit per proof, enabled control first. Refusal to ingest literals is a different outcome. |

Report explicit literal occurrence separately from operational necessity. Count project declarations separately from imported dependencies whenever module provenance permits. A checker startup failure supplies no per-declaration ranking.

Pre-run pin update at 21:29 UTC. Main advanced during instrument staging to 5ba5dbccbf863466f07e24238a93e1840b8ec7c8. The diff under formal/ and bootstrap/model/sporos_vm is empty. Use this newer snapshot for every job. No corpus export, elaboration or replay has run. The predictions and denominators above stand.
