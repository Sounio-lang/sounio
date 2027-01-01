# Pre-Registration — Pediatric Intractable Epilepsy Continuous Scalp-EEG Verdict (`2027-01-01`)

- **Author:** Demetrios Chiuratto Agourakis (`<demetrios@agourakis.med.br>`)
- **Studies:** `Study 1717` (Discovery — `chb01..chb05`, 5 pediatric patients) & `Study 1818` (Locked Blind Held-Out — `chb06..chb11`, 6 pediatric patients)
- **Protocol Status:** FROZEN and hashed into `protocol.sha256` **before** reading, parsing, or evaluating any held-out file (`data/chbmit/chb06-summary.txt` through `data/chbmit/chb11-summary.txt`).

## 1. Datasets & Locked SHA-256 Digests (CHB-MIT Scalp EEG Database)

| Split | Study ID | Patient File | SHA-256 |
| --- | --- | --- | --- |
| Discovery | `1717` | `data/chbmit/chb01-summary.txt` | `77e86183845192d147c88a9bb4263c2b4a32e936c6236029770f86ca2ea023db` |
| Discovery | `1717` | `data/chbmit/chb02-summary.txt` | `a4a84999f666652479bc0340d49c98f9c018a53b155e3164500f035dc35b025a` |
| Discovery | `1717` | `data/chbmit/chb03-summary.txt` | `8d74eb131a96959c7b2aec82215d232dc26c3012c4d98c2a1c5f5dac520f52b4` |
| Discovery | `1717` | `data/chbmit/chb04-summary.txt` | `5b4d79d2b50bb5dd4e9eb947d50bb797c3e066471d1bbc2a0f66dac1564a007d` |
| Discovery | `1717` | `data/chbmit/chb05-summary.txt` | `6f8c1724c71aaee20523d138129c4f4366ed1f9bb7f220b146fc503661b6a3b4` |
| Held-Out | `1818` | `data/chbmit/chb06-summary.txt` | `87ec0c8cb06d61154634bbcf900f2e525e83778ea9bc4e7a2b3143e27bbfe019` |
| Held-Out | `1818` | `data/chbmit/chb07-summary.txt` | `9a6136f392dc7c53fc1da6ed03aa7a096e6b836801f34eef91a0c963313179e2` |
| Held-Out | `1818` | `data/chbmit/chb08-summary.txt` | `d409ff3a74cb0b85310bd2f4428110e991d9e70969cf4ae8cc41de1671a3bd10` |
| Held-Out | `1818` | `data/chbmit/chb09-summary.txt` | `1ac673eacfa9d2fabb4f065aaed69ca79ca558c662e931383e0b4a39104d31b7` |
| Held-Out | `1818` | `data/chbmit/chb10-summary.txt` | `f63fbc9359c894a81f92ed126f0b813eb3cfc279f9a17b068ed3680abc575353` |
| Held-Out | `1818` | `data/chbmit/chb11-summary.txt` | `364cda908c4bafa6a41128afcd8283110fe00d147c5ce220c1edd228339e5739` |

Note: Only `chb01..chb05` were inspected during planning. Zero bytes of `chb06..chb11` were read prior to freezing this file into `protocol.sha256`.

## 2. Discovery Calibration (`Study 1717`: `chb01..chb05`)

- `197` `.edf` recordings, `308.88` continuous hours, `26` annotated seizures.
- Mean duration: `75.08 s`, range `[9 s, 120 s]`, `26/26` (`100%`) strictly below ILAE `300 s` status epilepticus threshold.
- Per-patient `file_Fano`: `chb01=0.854`, `chb02=0.943`, `chb03=0.838`, `chb04=1.439`, `chb05=0.895`.
- Per-patient `ISI_CV`: `chb01=1.067`, `chb02=0.697`, `chb03=1.999`, `chb04=1.448`, `chb05=0.628`.

## 3. Deterministic Parsing & Fail-Closed Contract

1. Parse `Channel k: A-B` differential pairs from the **first** channel block in each patient summary (skipping dummy `-` / `.` non-pair channels cleanly and counting `dummy_channels`); intern electrode labels, ignore self-loops, and deduplicate undirected edges `{A, B}`.
2. For each `File Name:` block: compute file duration from `File Start Time:` / `File End Time:` (`HH:MM:SS`, handling `HH >= 24` cleanly and wrap-around via `(end + 86400) - start` when `end < start`; default `3600 s` if clock lines are absent and increment `missing_clock_files`).
3. Parse `Number of Seizures in File: N` and accept both `Seizure Start Time: S seconds` and numbered `Seizure k Start Time: S seconds` (matching corresponding `End Time:`). Refuse fail-closed (`CHBMIT_REFUSED_BAD_INPUT`, non-zero exit) if parsed seizure count `!= N`, any `end_sec <= start_sec`, or file is missing/empty/has no `File Name:` blocks.

## 4. Locked Hypotheses on Held-Out `Study 1818` (`chb06..chb11`)

### H1 — Self-Limiting Pediatric Ictal Duration Below ILAE `300 s` Status Threshold
- Pooled held-out mean seizure duration lies in `[20.0 s, 180.0 s]`.
- Fraction of held-out seizures with duration `< 300 s` is `>= 0.90`.
- `100%` of held-out seizures satisfy `end_sec > start_sec`.

### H2 — Super-Poissonian Inter-Seizure Burstiness (Falsifiable Renewal Test)
For every held-out patient `p` in `chb06..chb11` with `S_p >= 2` seizures over cumulative recording duration `T_p`:
- Compute within-patient inter-seizure intervals `ISI_i = t_{i+1} - t_i` and normalize by that patient's mean ISI: `u_i = ISI_i / mean_ISI_p`.
- Compute pooled normalized dispersion `CV_norm = sample_SD(u)`.
- Compare against `B = 2,000` homogeneous uniform-arrival Monte Carlo surrogates placing `S_p` uniform arrival timestamps on `[0, T_p]` per patient (LCG `(seed * 1103515245 + 12345) & 2147483647`, initial `seed = 20270101`).
- **Pass criterion:** `CV_norm > 1.00` AND one-sided `perm_p = (ge + 1) / (B + 1) < 0.05`. Report `CONFIRMED` or `FALSIFIED` honestly!

### H3 — Bipolar 10-20 Scalp-Electrode Montage Curvature & Non-Tree Ring Closure
Across every held-out patient's deduplicated undirected bipolar 10-20 montage graph:
- `mean_F1 = mean(4 - deg(u) - deg(v)) < 0.0` (tracked in both `Dd64` and `f64` with `max_dd64_drift` reported).
- Exhaustive all-pairs BFS + exhaustive 4-point Gromov defect yields `max_2delta > 0` (proving non-tree cyclic sensor rings on the scalp).

## 5. Scientific Scope & Explicit Non-Claims

- **ESTABLISHED by design:** Exact parsing, duration/burstiness tests, and 10-20 montage topology over the 11 CHB-MIT clinical summary files (`Study 1717` + `Study 1818`).
- **NOT ESTABLISHED:** Waveform-level seizure detection or clinical bedside alarm sensitivity/specificity (raw multi-gigabyte CHB-MIT `.edf` waveforms are not vendored in this repository; only clinical annotation summaries are).
