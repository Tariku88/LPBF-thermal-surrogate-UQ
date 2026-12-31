# Uncertainty calibration of a physics-informed thermal surrogate for laser-based powder bed fusion of metals: shared ensemble bias and bias-corrected conformal prediction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25828216.svg)](https://doi.org/10.5281/zenodo.25828216)

Code, pre-registration records, reference fields, trained networks and result files for the article
"Uncertainty calibration of a physics-informed thermal surrogate for laser-based powder bed fusion of metals: shared ensemble bias and bias-corrected conformal prediction" by T.S. Tamir, S.S. Akhtar, A.F.M. Arif, M. Nouioua, P.K.M. Parameswarappa, A.S. Lone (King Fahd
University of Petroleum and Minerals), Z. Shen and G. Xiong (Institute of Automation, Chinese Academy of Sciences).

Every number, table and figure of the article is generated from the files in `results/` by the scripts listed below.

## Contents

| Folder | Content |
|---|---|
| `src/riuq3d/` | finite-difference (FD) solver (`fd3d.py`), condition sets, interval methods (`uqcore.py`, `p3methods.py`, `floor.py`) |
| `scripts/` | training, FD references, evaluation, frozen analyses, diagnosis, ablation, comparisons |
| `configs/` | condition sets of Study 1 (`conditions_3d.json`) and Study 2 (`conditions_p3.json`) |
| `PREREG_*.md` | pre-registered plans; their SHA-256 hashes and freeze times are in `results/` |
| `refs3d/` | FD reference temperatures at the evaluation points (`pts`: t, x, y, z; `T` in degrees C; `c`: condition) |
| `train3d/` | trained members: `ens_m0..3` (anchor weight 1e5) and `abl_f1e4_m0..3` (ablation, 1e4) |
| `results/` | result files of every analysis |
| `figures/` | figure and table scripts; `figures/lib/` holds the drawing library they use |
| `tests/` | unit tests of the interval methods |

The cached network predictions (about 1 GB) and the FD initialisation fields of the 120 training conditions
(about 1.5 GB) are not included; the scripts below regenerate both.

## Checking the pre-registrations

Each plan was hashed together with the code and condition files it fixes before the test references were computed.
The files are kept byte-identical, so the hashes can be checked directly:

```
sha256sum -c results/PREREG_phase2_3d.sha256          # Study 1
sha256sum -c results/PREREG_phase3_3d.sha256          # Study 2
sha256sum -c results/PREREG_ablation_anchor.sha256    # anchor-weight ablation
sha256sum -c results/PREREG_ablation_anchor_amend1.sha256
```

The freeze times are in the `.frozen_at` files and, for Study 1, on the last line of its hash file, which
`sha256sum` reports as one improperly formatted line. Study 1 and Study 2 of the article are called phase 2 and
phase 3 in the file names.

## Set-up

Tested with Python 3.12, PyTorch 2.11 (CUDA 12.8), NumPy 2.5, SciPy 1.18 and Matplotlib 3.11 on one NVIDIA GB10 GPU
with 128 GB of unified memory.

```
pip install -r requirements.txt
bash setup_upstream.sh                 # network code and released weights of Tang et al. (2024), MIT licence
export PYTHONPATH=src:upstream:pylib:scripts
```

`setup_upstream.sh` fetches the ThermoPINNs code at a fixed commit and applies one compatibility change
(`np.NAN` to `np.nan`); it does not change the physics, sampling, network, loss or optimiser. The queue scripts in
`scripts/` were run from `~/fourth_paper` and are kept unchanged because some of them are hashed; set the paths at
their top when running them elsewhere.

## From the scripts to the article

| Article | Script | Result file |
|---|---|---|
| Ensemble training (Section 2) | `gen_warm3d.py`, `run_member3d.py`, `train3d.py`, `queue_ens3d_lbfgs.sh` | `train3d/ens_m*/` |
| Held-out accuracy of the members | `validate_ens3d.py` | `ens3d_validation.json` |
| FD grid convergence | `p0_fd3d_timing.py` | `p0_fd3d.json`, `p0_dx005_row.json` |
| Study 1 conditions, Table 1 | `select_conditions3d.py` | `configs/conditions_3d.json` |
| Study 1 (Table 2) | `queue_p3d.sh`: `p3d_refs.py`, `p3d_eval.py`, `p3d_uq.py` | `p3d_uq.json` |
| Diagnosis (Fig. 2) | `p3d_diag.py` | `p3d_diag.json` |
| Choice of the tested method (retrospective) | `p3f_dev.py`, `p3m_dev.py` | `p3f_dev.json`, `p3m_dev.json` |
| Study 2 (Tables 3 and 4, Fig. 4) | `select_conditions_p3.py`, `queue_p3f.sh`: `p3f_refs.py`, `p3f_eval.py`, `p3f_uq.py` | `p3f_uq.json` |
| Field maps (Fig. 3) | `fig_field_extract.py` | `fig_field.npz`, `fig_field.json` |
| Released network | `released_offset_check.py` | `released_offset_check.json` |
| Anchor-weight ablation (Table 5) | `queue_abl_seq.sh`: `train3d.py`, `abl_eval.py`, `p3f_uq.py`, `abl_offset_eval.py`; then `abl_summary.py` | `abl_uq.json`, `abl_offset_eval.json`, `abl_summary_*.json` |
| Measured melt pools (Table 6) | `tang_compare.py`, `tang_stats.py` | `tang_compare.json`, `tang_compare_stats.json` |

Figures and tables are drawn from the result files only:

```
python figures/fig_design.py
python figures/fig_mechanism.py
python figures/fig_field.py
python figures/fig_study2.py
python figures/make_tables.py          # writes paper_tables/*.tex
```

## Measured melt pools

The five single tracks, their fitted heat-source parameters and the measured melt-pool width and depth are those of
J. Tang et al., On the calibration of thermo-microstructural simulation models for laser powder bed fusion process,
Additive Manufacturing 96 (2024) 104574.

## Citing

Version 1.0.0 of this repository, the version described in the article, is archived at
https://doi.org/10.5281/zenodo.25828216. The DOI https://doi.org/10.5281/zenodo.25828215 always resolves to the
latest version.

## Licence

Code: MIT (`LICENSE`). Data and result files: CC BY 4.0 (`LICENSE-DATA`).
