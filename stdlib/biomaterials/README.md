# `stdlib/biomaterials`

Physically anchored modeling and fail-closed epistemic safety refusal for bioresorbable aliphatic polyester tissue-engineering scaffolds (**PLLA**, **PLGA 50:50**, **PLGA 75:25**, **PCL**).

## Modules

- `hydrolytic_degradation.sio`: Coupled Pitt (1981) / Wang-Pan (2008) autocatalytic ester hydrolysis + Fickian oligomer diffusion RK4 solver, weak-acid ($\text{p}K_a = 3.86$) + bicarbonate interstitial electroneutrality $\text{pH}(t)$, molecular weights ($M_n, M_w, Đ$), open porosity $p(t)$, and exact mass conservation tracking.
- `scaffold_mechanics.sio`: Percolation-coupled Gibson-Ashby scaffold modulus decay combined with Avrami/Weibull vascularized neotissue ingrowth $E_{\text{tissue}}(t) = E_{\text{tissue,max}} (1 - \exp(-(t / \tau_{\text{regen}})^2))$.
- `epistemic_safety.sio`: `4x4` parameter covariance propagation (`epistemic::covariance::CovarianceMatrix`) via central finite-difference Jacobians for 1-sided 95% lower confidence bounds (`pH_min_lower95`, `E_min_lower95`) and fail-closed `BiomaterialRefusal` verdicts + strict panic helper `assert_scaffold_safe`.
- `drug_release_pbpk.sio`: Coupled triphasic drug-eluting scaffold release (surface burst, percolation Fickian diffusion, autocatalytic late bulk-erosion dump) + 2-compartment local/systemic PBPK RK4 solver with exact drug mass ledger (`<= 1e-12`), `4x4` covariance propagation, and fail-closed `DrugReleaseSafetyVerdict` (`AcceptedTherapeuticWindow`, `RefusedInitialBurstToxicity`, `RefusedLateErosionToxicDump`, `RefusedSubtherapeuticWindow`) + `assert_drug_release_safe`.
