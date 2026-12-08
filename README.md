# Eddy Closure Model

Data-driven eddy closure for the zonal-mean circulation of an idealized dry dynamical core (Dycore).
A **DDPM** (Denoising Diffusion Probabilistic Model) learns to generate the barotropic, zonal-mean
eddy momentum flux from the past state of the mean flow. A **Robinson model** then uses that flux
to step the mean wind forward.

## Motivation

Physically, the eddy momentum flux $[\overline{u'v'}]$ drives the evolution of the zonal-mean wind $[\overline{u}]$,
but $[\overline{u'v'}]$ cannot be computed directly from $[\overline{u}]$. That is the closure problem.
This project learns that missing link from Dycore output.

## Notation

| Symbol | Meaning |
|---|---|
| $\overline{x}$ | zonal mean of $x$ (e.g. $\overline{u}$ = zonal-mean zonal wind) |
| $x'$ | deviation from the zonal mean, $x' = x - \overline{x}$ |
| $\overline{u'v'}$ | zonal mean of the eddy momentum flux (EMF) |
| $[\overline{x}]$ | barotropic (pressure-weighted vertical mean) and zonal mean of $x$ |

Other variables follow the same pattern (e.g. $[\overline{T}]$).
The barotropic mean is pressure-weighted: $[x] = \frac{1}{p_s}\int_0^{p_s} x\,dp$.

## Pipeline

1. **Input:** $[\overline{u}]$ and $[\overline{T}]$ at the 41 time steps $t-40, \dots, t$ (the current time and the 10 days before it, 6-hourly). Set by `n_hist` = 41, the number of input steps.
2. **DDPM:** generates $[\overline{u'v'}]$ at the current time.
3. **Robinson model:** uses the current $[\overline{u'v'}]$ to compute $[\overline{u}]$ at the next time step.
4. Repeat for longer forecasts.

## Data

Location on lorenz: `/data92/PeterChang/Dycore_data/PR0/`, HDF5 files with one dataset per file.

| Folder | Variable | Shape (time, level, lat, lon) |
|---|---|---|
| `u/` | zonal wind u | (78000, 20, 64, 128) |
| `v/` | meridional wind v | (78000, 20, 64, 128) |
| `t/` | temperature T | (78000, 20, 64, 128) |
| `w/` | vertical velocity | (78000, 20, 64, 128) |
| `EMF/` | eddy momentum flux | (78000, 20, 64, 128) |
| `EHF/` | eddy heat flux | (78000, 20, 64, 128) |
| `p/` | pressure at each grid point | (78000, 20, 64, 128) |
| `ps/` | surface pressure | (78000, 1, 64, 128) |

- Main files: `PR0_500_20000day_<var>_6hourly.h5`, covering days 500–20000 (78,000 steps of 6 h, about 53 years after spin-up). Each is about 48 GB, float32.
- Grid: 64 latitudes × 128 longitudes, 20 sigma-like levels (pressure varies with ps, about 19–995 hPa).
- The files have no coordinate arrays or metadata. Latitudes and sigma levels must be reconstructed.
- `PR0_500_600day_*` are 400-step (100-day) subsets for quick tests.

## Training setup

- **Preprocessing:** `Code/preprocess.py` computes $[\overline{u}]$, $[\overline{T}]$ and $[\overline{u'v'}]$, shape (time, lat), into `data/<EXP>_barotropic_zonal_mean.nc` (netCDF with time and lat coordinates). The levels are sigma levels, so the pressure-weighted mean is $[x] = \sum_k x_k\,\Delta\sigma_k$ with half-levels $\sigma = 0, 0.05, \dots, 1$. Latitudes are T42 Gaussian latitudes.
- **Normalization:** z-score (mean 0, std 1) per variable, using statistics from the training period only. Never min-max to $[-1, 1]$, because atmospheric fields have no upper bound.
- **Split:** chronological walk-forward (train → valid → test, default 70/15/15), with an `n_hist`-step (41-step) gap between blocks so no input window overlaps another block. Expanding-window folds are optional.
- **DDPM:** 1-D U-Net over latitude, conditioned on the 82 input channels (41 steps × $[\overline{u}]$, $[\overline{T}]$). It uses epsilon prediction, a cosine schedule and 1000 diffusion steps.
- **Multi-level version:** `Code/preprocess_3d.py` makes `data/<EXP>_zonal_mean_sigma.nc` (time, 20 sigma levels, lat; level 0 is the top). `train_ddpm.py --levels` trains a 2-D U-Net over (level, latitude); `--norm per_lev` z-scores each level separately, `--norm global` uses one mean/std per variable.
- **Training options** (`Code/train_ddpm.py`): EMA of the weights (`--ema`), hemispheric flip augmentation (`--hemi-flip`, valid for the symmetric, topography-free dycore), early stopping on the validation loss (`--patience`, `--min-delta`). Every run checks the input window (t-40 … t) and the split before training.
- **Evaluation** (`Code/eval_ddpm.py`): DDIM ensemble (100 steps) at evenly spaced test times; ensemble-mean RMSE, fair CRPS and spread/skill, both cos(lat)-weighted and equal-weighted, overall and per level. The climatology is the training-period mean at each (level, latitude). `Code/baselines.py` scores an AR1 model of $[\overline{u'v'}]$ and a ridge regression from $[\overline{u}]$, $[\overline{T}]$ at time t on the same test times.
- **Output of each run:** `Figures/loss_<run>.png` (training / validation / testing loss vs epoch, updated every epoch), plus `runs/<run>/` (best and last weights, loss history, normalization stats).

## Structure

- `Code/`: `preprocess.py`, `preprocess_3d.py`, `ddpm_closure.py` (data, split, normalization, model, training, sampling, scores), `train_ddpm.py` (command-line training), `eval_ddpm.py` (ensemble evaluation), `baselines.py` (AR1 and regression baselines), `eddy_closure_ddpm.ipynb` (the original 1-D pipeline)
- `Figures/`: generated plots
- On lorenz only: `data/` (preprocessed fields), `runs/` (checkpoints), `logs/`

## Compute

- **lorenz** (CPU, 64-core EPYC): data processing. Project copy at `/data92/PeterChang/eddy_closure`.
- **Mac mini** (main editing machine): `~/Projects/eddy_closure` (code, README, Figures, notebook; no `data/`, `runs/`, `logs/`).
- **MacBook Air** (occasional editing): `~/Projects/eddy_closure`.
