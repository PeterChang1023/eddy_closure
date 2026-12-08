"""Zonal means on each sigma level (no vertical averaging) from Dycore output.

Outputs [u\\bar], [T\\bar] and [u'v'\\bar] with shape (time, lev, lat) into one netCDF file:
data/<EXP>_zonal_mean_sigma.nc. The zonal mean is taken along sigma surfaces (p = sigma * ps);
without topography ps varies little along a latitude circle, so this is close to a pressure-level mean.
Level k = 0 is the top (sigma full level 0.025), k = 19 is next to the surface (0.975).

Reads in time chunks (~0.7 GB per chunk per variable), one process per variable, one thread each.

Usage (on lorenz):
    OMP_NUM_THREADS=1 python preprocess_3d.py --exp PR0
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np
import xarray as xr

from preprocess import DATA_ROOT, OUT_ROOT, VARS, N_LEV, SIGMA_HALF, gaussian_latitudes

SIGMA_FULL = 0.5 * (SIGMA_HALF[:-1] + SIGMA_HALF[1:])


def zonal_mean(path, dset, chunk=1000):
    """Read a (time, lev, lat, lon) dataset in time chunks and return (time, lev, lat)."""
    with h5py.File(path, "r") as f:
        d = f[dset]
        nt, nlev, nlat, _ = d.shape
        assert nlev == N_LEV, f"expected {N_LEV} levels, got {nlev}"
        out = np.empty((nt, nlev, nlat), dtype=np.float32)
        t0 = time.time()
        for s in range(0, nt, chunk):
            x = d[s:s + chunk]
            out[s:s + chunk] = x.mean(axis=-1, dtype=np.float64)
            if (s // chunk) % 10 == 0:
                print(f"[{dset}] {s + len(x)}/{nt} steps, {time.time() - t0:.0f}s", flush=True)
    return out


def run_var(args):
    exp, name, dset = args
    path = os.path.join(DATA_ROOT, exp, dset, f"{exp}_500_20000day_{dset}_6hourly.h5")
    return name, zonal_mean(path, dset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="PR0")
    args = ap.parse_args()
    out_path = os.path.join(OUT_ROOT, f"{args.exp}_zonal_mean_sigma.nc")
    jobs = [(args.exp, name, dset) for name, dset in VARS.items()]
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        results = dict(ex.map(run_var, jobs))
    nt, nlev, nlat = results["u"].shape
    ds = xr.Dataset(
        {k: (("time", "lev", "lat"), v) for k, v in results.items()},
        coords={"time": 500.0 + np.arange(nt) * 0.25, "lev": SIGMA_FULL, "lat": gaussian_latitudes(nlat)},
    )
    ds["time"].attrs.update(units="days", long_name="model day (6-hourly)")
    ds["lev"].attrs.update(units="1", long_name="sigma full level (0 = top, 1 = surface)")
    ds["lat"].attrs.update(units="degrees_north", long_name="Gaussian latitude (T42)")
    ds["u"].attrs.update(units="m s-1", long_name="zonal-mean zonal wind on sigma levels")
    ds["T"].attrs.update(units="K", long_name="zonal-mean temperature on sigma levels")
    ds["EMF"].attrs.update(units="m2 s-2", long_name="zonal-mean eddy momentum flux u'v' on sigma levels")
    ds.attrs.update(description="Zonal mean on each sigma level of Dycore output.", source=os.path.join(DATA_ROOT, args.exp))
    ds.to_netcdf(out_path + ".tmp", format="NETCDF4")
    os.replace(out_path + ".tmp", out_path)
    print("saved", out_path, {k: v.shape for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
