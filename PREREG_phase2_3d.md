# Phase 2 pre-registration: does c3's advantage under strong shift carry over to 3D?

**Status: DRAFT, awaiting approval.** It is frozen (sha256 in `results/PREREG_phase2_3d.sha256`)
**before** any test-condition FD reference is computed and before any network is evaluated
on a test condition. The condition screen below used only the FD solver's peak temperature.
No network outputs and no UQ quantities were used.

## Background

Paper 3 (2D) found that the residual-informed ensemble interval `c3` beat purely statistical
intervals mainly under strong shift. The clearest case was the spatial split: rupinn_2d CE 0.082
vs 0.32 for `scale` and `conf_ens`. Phase 1 (`RESULTS_phase1.md`) showed that the ensemble's value
lies in averaging, and that dropping the members is costly. This phase asks whether the same holds
for a 3D LPBF thermal PINN with a real third dimension.

**System under test.** A K=4 ensemble of the released 12-input 3D network architecture
(`train3d/ens_m{0..3}`), trained with identical arguments except the seed. The recipe has three steps:
1. dx=0.01 FD warm start (120 conditions per member, `gen_warm3d.py`, rng 10000+seed).
2. Physics fine-tune with a permanent data anchor.
3. 4000 full-batch LBFGS iterations.

Validated against FD (`results/ens3d_validation.md`): members score nominal rel-L2 0.024–0.035 and
held-out 0.025–0.041, against 0.030 / 0.028 for the released network. The members are
**physics-trained but data-warm-started**, and the paper will disclose this. The released single
network is evaluated as an extra single-model case (exploratory).

## Conditions (`src/riuq3d/conditions_3d.py`, selected set in `configs/conditions_3d.json`)

The ensemble was trained over the whole upstream input box: P 50–160 W, v 500–1500 mm/s, and Goldak
a, cf ∈ [0.02, 0.08], b ∈ [0.02, 0.2], cr ∈ [0.02, 0.3] mm. Unlike paper 3 there is no inner
training box: **in-box = in-distribution, and every shift lies outside the box** along directions
declared in advance. k and ρc_p are network inputs, but the physics does not use them, so they are
fixed at the box midpoints.

| group | n | definition |
|---|---|---|
| calib | 8 | in-box, Latin hypercube; used only to fit each arm's scalar(s) |
| interp | 12 | in-box, independent Latin hypercube (in-distribution test) |
| extrap | 21 | one parameter group out of the box, moderate margin; 7 directions × 3: P high (170–195 W), P low (30–45 W), v high (1600–1850), v low (350–450), beam wide (a, cf 0.09–0.12), beam narrow (a, cf 0.012–0.016), pool deep (b 0.22–0.28, cr 0.33–0.42) |
| far | 12 | two parameter groups out together, larger margins; 6 directions × 2 (see `FAR_DIRS`) |

All draws come from fixed seeds. `check()` verifies the following:
- calib and interp lie in the box.
- Each extrap condition is outside in exactly its declared group.
- Each far condition is outside in exactly two groups.
- There are no duplicates.

**Physics screen, declared in advance:** a candidate is kept only if its final-time FD peak is
≤ 2800 °C. The model has no vaporisation physics, and UMAX = 3000. Extrap and far candidates must
also melt (peak ≥ 1345 °C). The screen uses dx=0.02, or dx=0.01 for narrow beams. Rejected
candidates are logged, and the next seeded candidate replaces them.

**Screen outcome (run 2026-12-22, 243 s; `scripts/select_conditions3d.py`):**
- 53 conditions were selected, and `check()` reports no problems.
- 20 candidates were rejected:
  - 7 too hot (> 2800 °C): 1 interp, 1 beam_narrow, 1 v_low, 3 Phigh_vhigh.
  - 13 that never melt: 7 P_low, 5 Plow_wide, 1 vlow_deep.
- The melt rule therefore shapes the P_low and Plow_wide directions. Their kept conditions are the
  hotter corner of each direction: P_low pairs the low power with narrow beams or high v. This is
  disclosed and is not a test outcome.
- Selected peaks span 1049–2494 °C.
- Five conditions need dx=0.005 references (3 beam_narrow, 2 vhigh_narrow).

Every condition's distance to the nearest warm-start condition is recorded (`nn_warm`). In-box
conditions sit at 0.13–0.39; shifted ones at 0.24–1.43, in box-normalised units.
**Validation conditions (rng 55555) are not reused.**

## References

- FD at dx=0.01 (`fd3d.solve`, validated in Phase 0: the released net vs FD gives rel-L2 0.030).
- **Fine-reference rule:** a condition with min(a, cf) < 0.02 mm uses dx=0.005, restricted to the
  dx=0.01 cells by 2×2×2 averaging.
- **Resolution gate, run before scoring:** the 3 remaining conditions with the smallest min(a, cf)
  are also solved at dx=0.005. If any has rel-L2 (dx=0.01 vs restricted dx=0.005) > 0.01 on the
  evaluation points, every condition with a min axis at or below that one switches to dx=0.005.

## Evaluation points

- Snapshots t ∈ {0.25, 0.5, 0.75, 1.0}. These are normalised times; the source centre sits at x = 1.5 t.
- Source-relative box: ξ = x − 1.5t ∈ [−1.0, 0.3], y ∈ [0, 0.4], z ∈ [−0.4, 0.03], clipped to the
  domain. All dx=0.01 cell centres at stride 2, giving about 28k points per snapshot.
- The same points are used for every arm and every network.

The box is fixed in advance and does not depend on the reference field. The spatial-bootstrap tiles
are defined per condition as snapshot (4) × ξ-bins (4) × z-bins (2) = 32 tiles; these are chosen
deliberately rather than inherited from 2D.

## Arms (uqcore, unmodified; residual = the training PDE residual, `EquationClass`)

- **Ensemble (K=4):** `c3`, `scale`, `conf`, `conf_ens`, `conf_res`, and `ens_res_only`.
- **Single member k = 0..3:** `res_only`, `conf`, `conf_res`, `conf_picp`.
- **Released net (exploratory):** the same four single-model arms.

All arms are fitted on calib only. Fitted parameters that hit a grid endpoint are reported (uqcore
warning).

## Splits

- **interp / extrap / far:** fit on calib, score on the group.
- **spatial:** on the interp conditions only. For each condition and snapshot, d is the Euclidean
  distance to the source centre (1.5t, 0, z_surf). Arms are **fitted on d ≤ median(d) and scored on
  d > median(d)**. This is the 3D analogue of paper 3's "fit near the laser, score the far half". It
  deliberately breaks exchangeability.

## Statistics

The bootstrap is a paired, two-stage cluster bootstrap: conditions first, then tiles within each
condition. It uses B = 2000 and seed 0, via `fastboot.py`, which Phase 1b verified to be identical
to `p1_c1_c3.boot`. CE is the mean absolute miscalibration over the 10 central levels
0.05–0.95, the same as in Phase 1.

## Hypotheses

The strong-shift tests are **far** and **spatial**. A hypothesis passes only if it passes in
**both**: this is an intersection-union test, so no multiplicity adjustment is needed.

- **H1 (c3 beats the global rescale):** ΔCE(`c3` − `scale`) upper 95% bound < 0, in far and
  spatial.
- **H2 (c3 beats spread conformal):** ΔCE(`c3` − `conf_ens`) upper bound < 0, in far and spatial.
- **H3 (no in-distribution cost):** on interp, ΔCE(`c3` − `scale`) and ΔCE(`c3` − `conf_ens`)
  upper bounds < +0.02 (non-inferiority, the same margin as Phase 1).

**Secondary (3D replication of Phase 1; reported, with no claim beyond it):**

- **S1:** single-member `res_only` is non-inferior to `c3` (every member; UB < +0.02), in
  every group.
- **S2:** `ens_res_only` is non-inferior to `c3`, in every group.
- **S3:** single-member `conf_res` reaches cov95 ≥ 0.93 in far and spatial. Its median width95 is
  reported as a ratio to `c3`'s.
- **Extrap:** H1 and H2 contrasts per direction, reported descriptively with CIs.

## Predictions, written down before any test data exist

- **H1 spatial: pass.** In 2D, c3 beat `scale` on all three ensembles' spatial splits, two of them
  by a wide margin.
- **H1 far: uncertain.** In 2D far the gap was small (0.035 vs 0.041).
- **H2 spatial: pass. H2 far: likely fail.** In 2D far, `conf_ens` was slightly better: 0.031 vs 0.035.
- **H3: pass.**
- **S1: fail** (2D: 0/12). **S2: pass in interp and extrap; unclear under strong shift.**

**A 3D-specific risk, flagged in advance:** the members agree closely and share a systematic
offset, about +1 °C in cold regions and 25.7–26.6 °C at t=0. The ensemble spread cannot see a
common bias. In the cool far half of the spatial split this offset may dominate the error, so
narrow intervals would under-cover. If that happens it is a finding, reported as such; it is not
fixed after the fact.

A confirmation counts only where it agrees with the predictions above. An unexpected pass or fail
is reported as observed and is not promoted into a claim.

## Compute budget (DGX, GPU free)

| Step | Work | Wall time |
|---|---|---|
| FD references at dx=0.01 | 48 conditions × about 100 s | ~1 h, run 2 at a time |
| FD references at dx=0.005 | 5 fine + 3 gate conditions × about 65 min | ~4.5 h, run 2 at a time, alongside the dx=0.01 batch |
| Residuals and predictions | 5 networks × 53 conditions × about 110k points | under 1 h |
| Bootstrap | — | under 1 h |

Wall time from the freeze to results is about 6–7 h.

## Outputs

- `results/p3d_uq.json`: point metrics, fitted parameters and bootstrap CIs per group and arm.
- `results/RESULTS_phase2_3d.md`: the tables, plus a pass/fail line per hypothesis against the
  predictions.
