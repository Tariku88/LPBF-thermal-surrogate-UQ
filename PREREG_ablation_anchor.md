# Anchor-weight ablation of the 3D ensemble (written and hashed before any ablated member exists)

## Question
Does the weight of the permanent data anchor in the final L-BFGS stage set the shared warm offset of the ensemble
in the cool regimes, and does BCC keep its Study 2 gains on an ensemble trained with a weaker anchor?

## Manipulation (the only change)
Each member k = 0..3 is retrained from its own Adam-stage state `train3d/ens_mk/ckpt_adam4000.pth`, with its own
anchor data `warm3d/mk_dx01.npz`, seed k, 4000 full-batch L-BFGS iterations and all other settings of the original
recipe, except `--anchor-floor 1e4` instead of `1e5`. Outputs: `train3d/abl_f1e4_mk/`.
A weight of 0 was piloted on member 0 and lost the solution (relative L2 at the nominal condition 1.10 after 250
iterations); it is not part of the ablation. The 1e4 pilot reached 0.199 at 250 iterations (original run 0.178).

## Analysis (fixed now, code unchanged)
1. Predictions of the four ablated members and the released network on the frozen Study 2 points
   (`scripts/abl_eval.py`, a copy of `p3f_eval.py` with only the network list and output folder changed;
   output `cache/abl/`).
2. The frozen Study 2 analysis `scripts/p3f_uq.py`, unchanged, run with `P3F_CACHE=cache/abl`,
   `P3F_OUT=results/abl_uq.json`; same conditions, references, gate decisions, bootstrap (B = 2000, seed 0).
3. Descriptive offsets: `scripts/abl_offset_eval.py` on the four ablated members (12 calibration conditions).

## Quantities reported (all, whatever their direction)
- A1 accuracy: relative L2 and MAE of the ablated ensemble mean per group, against the original ensemble.
- A2 offset: regime offsets fitted on the calibration conditions, and the mean error of the ensemble mean where
  the reference is below 30 C, per group, against the original (1.59, 1.69, 1.80 C on interp, extrap, far).
- A3 the four primary tests of Study 2 (H1 to H4, same rules) on the ablated ensemble.

## Predictions (recorded before the run)
- P1: the ablated ensemble mean stays accurate: relative L2 on the interpolation group below 0.05.
- P2: direction of the change in the cool-region offset is NOT predicted (two-sided); reported as observed.
- P3: BCC keeps H1, H2 and H4 on the ablated ensemble; H3 outcome not predicted.

## Status
Descriptive ablation, one alternative anchor weight, one training run per member. It is not a replication of
Study 2 and is reported as an ablation. Any deviation from this file is reported as such.
