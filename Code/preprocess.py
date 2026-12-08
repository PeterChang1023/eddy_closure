"""Compute barotropic (pressure-weighted vertical mean) zonal means from Dycore output.

Outputs [u\\bar], [T\\bar] and [u'v'\\bar] with shape (time, lat) into one netCDF file.

The model levels are sigma levels (p = sigma * ps), so the pressure-weighted vertical mean
of a column is  [x] = (1/ps) * sum_k x_k * dp_k = sum_k x_k * dsigma_k,  with sigma
half-levels 0, 0.05, ..., 1. The barotropic mean is taken per column, then the zonal mean.

Usage (on lorenz):
    python preprocess.py --exp PR0
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import xarray as xr

DATA_ROOT = "/data92/PeterChang/Dycore_data"
OUT_ROOT = "/data92/PeterChang/eddy_closure/data"
# variable name in this project -> (folder / dataset name in the Dycore files)
VARS = {"u": "u", "T": "t", "EMF": "EMF"}
N_LEV = 20
SIGMA_HALF = np.linspace(0.0, 1.0, N_LEV + 1)
DSIGMA = np.diff(SIGMA_HALF).astype(np.float64)  # sums to 1


def gaussian_latitudes(n):
    """Gaussian latitudes in degrees, south to north (T42 grid uses n = 64)."""
    x, _ = np.polynomial.legendre.leggauss(n)
    return np.rad2deg(np.arcsin(x))


def barotropic_zonal_mean(path, dset, chunk=1000):
    """Read a (time, lev, lat, lon) dataset in time chunks and return (time, lat)."""
    with h5py.File(path, "r") as f:
        d = f[dset]
        nt, nlev, nlat, _ = d.shape
        assert nlev == N_LEV, f"expected {N_LEV} levels, got {nlev}"
        out = np.empty((nt, nlat), dtype=np.float32)
        t0 = time.time()
        for s in range(0, nt, chunk):
            x = d[s:s + chunk].astype(np.float64)            # (c, lev, lat, lon)
            col = np.tensordot(DSIGMA, x, axes=(0, 1))        # (c, lat, lon) vertical mean
            out[s:s + chunk] = col.mean(axis=-1)              # zonal mean
            if (s // chunk) % 10 == 0:
                print(f"[{dset}] {s + len(x)}/{nt} steps, {time.time() - t0:.0f}s", flush=True)
    return out


def run_var(args):
    exp, name, dset = args
    path = os.path.join(DATA_ROOT, exp, dset, f"{exp}_500_20000day_{dset}_6hourly.h5")
    return name, barotropic_zonal_mean(path, dset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="PR0")
    args = ap.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    out_path = os.path.join(OUT_ROOT, f"{args.exp}_barotropic_zonal_mean.nc")
    jobs = [(args.exp, name, dset) for name, dset in VARS.items()]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        results = dict(ex.map(run_var, jobs))

    nlat = results["u"].shape[1]
    nt = results["u"].shape[0]
    ds = xr.Dataset(
        {k: (("time", "lat"), v) for k, v in results.items()},
        coords={"time": 500.0 + np.arange(nt) * 0.25, "lat": gaussian_latitudes(nlat)},
    )
    ds["time"].attrs.update(units="days", long_name="model day (6-hourly)")
    ds["lat"].attrs.update(units="degrees_north", long_name="Gaussian latitude (T42)")
    ds["u"].attrs.update(units="m s-1", long_name="barotropic zonal-mean zonal wind [u_bar]")
    ds["T"].attrs.update(units="K", long_name="barotropic zonal-mean temperature [T_bar]")
    ds["EMF"].attrs.update(units="m2 s-2", long_name="barotropic zonal-mean eddy momentum flux [u'v'_bar]")
    ds.attrs.update(description="Barotropic (sigma/pressure-weighted vertical mean) and zonal mean of Dycore output.",
                    sigma_half_levels=SIGMA_HALF, source=os.path.join(DATA_ROOT, args.exp))
    ds.to_netcdf(out_path + ".tmp", format="NETCDF4")
    os.replace(out_path + ".tmp", out_path)
    print("saved", out_path, {k: v.shape for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
