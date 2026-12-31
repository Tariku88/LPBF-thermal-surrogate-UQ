# Phase 3 (3D) pre-registration: offset-corrected spread conformal (BCC)

Status: FROZEN at the time recorded in `results/PREREG_phase3_3d.sha256`.
- When the plan was frozen, the FD references for the new conditions were being computed. No network had been evaluated
  on them, and no reference value had been read.
- The queue (`scripts/queue_p3f.sh`) refuses to evaluate the networks until the hash file exists and every hash in it
  matches.

## 1. Background

**Phase 2 (pre-registered; `RESULTS_phase2_3d.md`).** Residual-informed intervals (c3) did not transfer to 3D. Under the
spatial split, every residual-driven arm under-covered (c3 cov95 0.896).

**Post-hoc diagnostic (`RESULTS_phase2_3d_posthoc.md`).**
- Far from the source the error has a floor, mostly a warm offset shared by the four members.
- |r| falls about 10-fold over the same distance, so the residual cannot see the floor.

**Development on the Phase 2 data, in-sample for every choice below** (`RESULTS_phase3_dev.md`, `results/p3f_dev.json`,
`results/p3m_dev*.json`, `results/p3f_smoke400_phase2.json`).
- **The floor term fails.** A residual-weighted floor term (c3f) either collapses to c3 (pooled fit) or to a
  residual-free floor (stratified fit).
- **The constant floor is not robust.** In conformal form it fixes the spatial split but degrades the far group.
- **The offset correction is the best of 16 candidate arms.** It subtracts the median calibration error in fixed
  thermal regimes, then applies spread conformal. It is the only arm with CE ≤ 0.014 and cov95 between 0.937 and 0.952
  in all four groups.
- **Nothing adds to the correction.** After it, the fitted floor is 0, and Mondrian calibration by regime adds nothing.
- **Power check, B = 400 on the 12-condition Phase 2 groups.** CE differences vary widely between conditions, while
  MAE and the 95% interval score (a proper scoring rule) are measured precisely.
- **Changes made before any Phase 3 test data existed:**
  - interp and far were doubled from the first draw (16 and 18 conditions) to 32 and 36, with the first draws unchanged;
  - the primary hypotheses use MAE and the interval score, with CE tested as non-inferiority, plus one superiority
    test where the power check supports it.

## 2. Methods (K = 4 ensemble: mean and spread over members, mean |r| over members)

Every interval is mean ± mult·w at the 10 central levels from 0.05 to 0.95. The code is `src/riuq3d/p3methods.py` and
`src/riuq3d/floor.py`; uqcore is unmodified.

**Offset correction (all db_ arms).**
- Thermal regimes of the ensemble-mean prediction: below 30 °C, 30 to 100, 100 to 500, 500 to 1345 and above 1345 °C
  (the melting point).
- The shift in each regime is the median of (mean − reference) over the calibration points of that split, or 0 if the
  regime has fewer than 100 points.
- The shift is subtracted from the mean before the interval method is fitted and applied.

| arm | mean | w | calibration | role |
|---|---|---|---|---|
| **db_conf_ens = BCC** | corrected | s | split conformal | **proposed** |
| conf_ens | raw | s | split conformal | main baseline (best in Phase 2) |
| conf | raw | 1 | split conformal | baseline |
| conf_beta | raw | s + median(s_cal) | split conformal | normalised conformal with the classic sensitivity parameter |
| mond_s | raw | s | Mondrian, 5 quantile bins of s | local (conditional) calibration |
| mond_r | raw | s | Mondrian, 5 quantile bins of \|r\| | residual-binned Mondrian |
| mond_T | raw | s | Mondrian by thermal regime | regime calibration without correction |
| floor_g, floor_cs | raw | sqrt(s² + c²) | split conformal; c by \|r\|-stratified Gaussian CE or conformal CE | floor term |
| c3, scale | raw | sqrt(s² + γ(UMAX\|r\|)²), βs | Gaussian, scalar by CE | Phase 2 arms |
| db_conf, db_conf_beta, db_mond_s, db_mond_T, db_floor_cs | corrected | as above | as above | the correction added to other methods |

## 3. Data (`configs/conditions_p3.json`, hashed in `results/conditions_p3.sha256`)

- **Same box, shift directions, physics screen, evaluation points and resolution gate as Phase 2.**
- **New seeds** 20261301 to 20261304. Group sizes:
  - calib 12;
  - interp 32;
  - extrap 2 per direction (14);
  - far 6 per direction (36).
  - Total 94 conditions; 34 candidates were rejected by the screen.
- **dx = 0.005 references:** eight narrow-beam conditions.
- **Resolution gate:** far_00, interp_09 and far_16 are also solved at dx = 0.005, with tolerance rel-L2 0.01. A failure
  triggers the Phase 2 rule.

## 4. Splits, metrics and inference

- **Splits.**
  - interp, extrap and far are fitted on calib.
  - spatial uses the interp conditions: fitted on d ≤ the per-condition median distance to the source centre, scored on d > median.
- **Metrics.**
  - MAE of the mean an arm uses.
  - IS95: the 95% interval score, width + (2/0.05)·excess.
  - CE: mean |empirical − nominal| coverage over the 10 levels.
  - CE_d: mean CE over the distance quintiles of the scored set.
  - Also cov95 and the median width95.
- **Inference.**
  - Paired two-stage cluster bootstrap: conditions, then tiles (snapshot × 4 ξ-bins × 2 z-bins); B = 2000, seed 0.
  - Each verdict uses the 95% percentile interval of the paired difference.
  - Non-inferiority margin for CE: +0.02.
  - A hypothesis that names several groups passes only if it passes in each of them.

## 5. Hypotheses

**Primary**
- **H1 (accuracy):** ΔMAE(corrected − raw ensemble mean) upper bound < 0 in interp, extrap, far and spatial.
- **H2 (interval quality):** ΔIS95(BCC − conf_ens) upper bound < 0 in interp and spatial.
- **H3 (calibration not worse):** ΔCE(BCC − conf_ens) upper bound < +0.02 in interp, extrap, far and spatial.
- **H4 (spatial calibration):** ΔCE(BCC − conf_ens) upper bound < 0 in spatial.

**Secondary**

| id | test |
|---|---|
| S1 | ΔIS95(BCC − conf_ens) in extrap and far (shifted parameters) |
| S2 | ΔCE(BCC − c3) in far and spatial |
| S3a, S3b | ΔCE(BCC − mond_s), ΔCE(BCC − conf_beta) in far and spatial |
| S3c | ΔIS95(BCC − mond_s), ΔIS95(BCC − conf_beta) in all groups |
| S4 | floor_g beats conf_ens on CE in far and spatial |
| S5 | ΔCE(db_mond_T − BCC) in all groups (does regime Mondrian add to the correction?) |
| S6 | replication of the Phase 2 failure: c3 spatial cov95 upper bound < 0.93 |
| S7 | BCC cov95 ≥ 0.93 in every group (point estimate) |
| S8 | ΔCE_d(BCC − conf_ens) in far and spatial |
| S9 | ΔIS95(db_x − x) for x = mond_s, conf_beta, conf, mond_T in all groups (the correction added to other methods) |
| S10 | worst group per arm: max CE, min cov95, and max CE upper bound over the four groups |

## 6. Predictions, written before any test data exist

Development values come from the 12-condition Phase 2 groups, in-sample, with B = 400.

| test | prediction | development |
|---|---|---|
| H1 | pass in all four groups | −0.81, −0.81, −0.68, −0.63 °C; every upper bound ≤ −0.37 |
| H2 | pass | interp −5.1 [−6.0, −4.2]; spatial −5.1 [−6.3, −3.8] |
| H3 | pass; far is the closest | upper bounds 0.009, 0.012, **0.028**, 0.006 (far fails at n = 12; expected about 0.01 at n = 36) |
| H4 | pass, uncertain | −0.025 [−0.057, +0.006] at n = 12 (expected upper bound about −0.006 at n = 32 if the effect holds out of sample) |
| S1 | no gain: extrap uncertain, far fail | extrap [−7.0, +0.3]; far [−8.6, +17.1] |
| S2 | spatial pass, far uncertain | spatial [−0.19, −0.12]; far [−0.03, +0.03] |
| S3a, S3b | uncertain in both groups | crossing zero |
| S3c | BCC better under far and extrap shift; worse than conf_beta and similar to mond_s on spatial; similar on interp | far vs conf_beta [−70.9, −9.3]; spatial vs conf_beta [+0.1, +2.0] |
| S4 | fail | far [−0.03, +0.07] |
| S5 | no difference | all intervals within ±0.004 |
| S6 | pass (the failure replicates) | 0.896 [0.875, 0.914] |
| S7 | pass, narrowly in far and spatial | 0.937, 0.938 |
| S8 | uncertain | crossing zero |
| S9 | the correction helps mond_s in interp, hurts conf_beta, and leaves conf unchanged | conf_beta spatial 10.8 → 14.5 |
| S10 | BCC has the smallest worst-group CE of all arms | 0.014, against ≥ 0.042 for the others |

A confirmation counts only where it agrees with the prediction. An unexpected pass or fail is reported as observed and
is not promoted into a claim.

**Known risks.**
- The correction is a fixed per-regime shift. Under strong parameter shift, the offset may not equal its calibration
  value; the far group (S1) tests this.
- BCC under-covers slightly at 95% in development.
- Development is in-sample, so the effect sizes above are upper estimates.

## 7. Compute

The FD references run on the DGX: the extended design started 2026-12-23 14:33, with two coarse workers (86 conditions)
and four fine workers (11 solves at dx = 0.005). Then come the network evaluation (minutes) and this analysis (about 1 h).
