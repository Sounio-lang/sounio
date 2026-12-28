<!-- docs:meta
topic_id: repo.docs.audit.venlafaxine-xr-portal-v2
authority: repo_only
audience: users
last_validated: 2026-12-28
validated_by: tests/run-pass/darwin_venlafaxine_xr_odv_ratio_literature.sio
source_of_truth: docs/governance/topic-registry.v1.json#repo.docs.audit.venlafaxine-xr-portal-v2
-->

# Venlafaxine XR v2 literature comparison

The original dissertation API still uses systemic input and its original
phenotype series. Its PM and UM blood ratios (0.347 and 2.502) miss the
[Shams serum thresholds](https://pubmed.ncbi.nlm.nih.gov/16958828/).
Neither that series nor the thresholds are inputs to the portal coefficients.
The v2 comparison is conditional on the assumptions below. It does not
validate the original scenario or establish clinical accuracy.

## Inputs

* Use configuration C from the [structural audit](VENLAFAXINE_PGX_STRUCTURE_AUDIT_2026-09-26.md).
  For relative activity s, total hepatic removal is 83s + 13 L/h in the
  infinite permeability limit. The ODV mass yield is
  43s / (83s + 13) × 263.38 / 277.40. Central renal clearance is 4 L/h.
  The 43 L/h from [Lessard](https://pubmed.ncbi.nlm.nih.gov/10780263/)
  is an oral metabolic clearance used as a model approximation.
* At CYP2C19 activity score 2 use the [simulated exposure ratios](https://pubmed.ncbi.nlm.nih.gov/38443631/)
  at CYP2D6 scores 0, 1, 2 and 3. The ODV ratio divided by the parent ratio
  gives s = 0.17/3.65, 0.75/1.84, 1 and 1.11/0.61. Transferring relative
  0–96 h AUC to a formation coefficient is a hypothesis.
* Use the [label lower bound](https://www.accessdata.fda.gov/drugsatfda_docs/label/2021/020699s114lbl.pdf#page=28)
  of 92% absorbed. Delivery is portal. Applying systemic bioavailability
  again would count first pass twice. Absorption cancels in the periodic ratio.
* Configuration C calibrates ODV clearance as 0.43 × 0.38 × 70 = 11.438 L/h.
  This parameter dominates the result. The [EMA assessment, page 11](https://www.ema.europa.eu/en/documents/withdrawal-report/withdrawal-assessment-report-ellefore_en.pdf#page=11)
  implies about 22.4 L/h total plasma clearance from IV renal clearance
  and its share. Simply substituting that estimate gives UM 2.99.
  Correcting for [blood/plasma partition](https://cdn.ymaws.com/www.issx.org/resource/resmgr/workshop/2023_workshop/workshop_slides/s1.4_callegari_slides.pdf#page=19)
  with fixed parent blood kinetics gives 3.28. Both miss the UM threshold.
  A serum monitoring threshold and a steady-state blood average measure
  different quantities. Agreement under calibration cannot identify clearance.

## Regression contract

Run tests/run-pass/darwin_venlafaxine_xr_odv_ratio_literature.sio with
both engines. For the same 75 mg q24h regimen, backward Euler and matching
right-endpoint integration give ratios about 0.171, 1.453, 3.408 and 5.850.
At step sizes 0.5, 0.25 and 0.125 h the interval must contain the independent
steady-state solution and lie inside the original bands. Each mass residual
must stay below 1e-6 mg. The legacy interval must still contain its own
analytic ratio at 0.5 h. The original dissertation parity reference continues
to exercise the systemic step.
