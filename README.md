# Eddy Closure Model

Data-driven eddy closure for the zonal-mean circulation of an idealized dry dynamical core (Dycore).
A **DDPM** (Denoising Diffusion Probabilistic Model) learns to generate the barotropic, zonal-mean
eddy momentum flux from the past state of the mean flow. A **Robinson model** then uses that flux
to step the mean wind forward.

## Motivation

Physically, the eddy momentum flux [u'v'\bar] drives the evolution of the zonal-mean wind [u\bar],
but [u'v'\bar] cannot be computed directly from [u\bar]. That is the closure problem.
This project learns that missing link from Dycore output.

## Notation

| Symbol | Meaning |
|---|---|
| `x\bar` | zonal mean of x (e.g. `u\bar` = zonal-mean zonal wind) |
| `x'` | deviation from the zonal mean |
| `u'v'\bar` | zonal mean of the eddy momentum flux (EMF) |
| `[x\bar]` | barotropic (pressure-weighted vertical mean) and zonal mean of x |

Other variables follow the same pattern (e.g. `[T\bar]`).
The barotropic mean is pressure-weighted: `[x] = (1/ps) ∫ x dp`.

## Pipeline

1. **Input:** [u\bar] and [T\bar] at the 41 time steps t-40, ..., t (the current time and the 10 days before it, 6-hourly). Set by `n_hist` = 41, the number of input steps.
2. **DDPM:** generates [u'v'\bar] at the current time.
3. **Robinson model:** uses the current [u'v'\bar] to compute [u\bar] at the next time step.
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

- **Preprocessing:** `Code/preprocess.py` computes [u\bar], [T\bar] and [u'v'\bar], shape (time, lat), into `data/<EXP>_barotropic_zonal_mean.nc` (netCDF with time and lat coordinates). The levels are sigma levels, so the pressure-weighted mean is `sum_k x_k dsigma_k` with half-levels 0, 0.05, …, 1. Latitudes are T42 Gaussian latitudes.
- **Normalization:** z-score (mean 0, std 1) per variable, using statistics from the training period only. Never min-max to [-1, 1], because atmospheric fields have no upper bound.
- **Split:** chronological walk-forward (train → valid → test, default 70/15/15), with an `n_hist`-step (41-step) gap between blocks so no input window overlaps another block. Expanding-window folds are optional.
- **DDPM:** 1-D U-Net over latitude, conditioned on the 82 input channels (41 steps × [u\bar], [T\bar]). It uses epsilon prediction, a cosine schedule and 1000 diffusion steps.
- **Output of each run:** `Figures/loss_<run>.png` (training / validation / testing loss vs epoch, updated every epoch), plus `runs/<run>/` (best and last weights, loss history, normalization stats).

## Structure

- `Code/`: `preprocess.py`, `ddpm_closure.py` (data, split, normalization, model, training), `eddy_closure_ddpm.ipynb` (runs everything)
- `Figures/`: generated plots
- On lorenz only: `data/` (preprocessed fields), `runs/` (checkpoints), `logs/`

## Compute

- **lorenz** (CPU, 64-core EPYC): data processing. Project copy at `/data92/PeterChang/eddy_closure`.
- **Mac mini** (main editing machine): `~/Projects/eddy_closure` (code, README, Figures, notebook; no `data/`, `runs/`, `logs/`).
- **MacBook Air** (occasional editing): `~/Projects/eddy_closure`.
