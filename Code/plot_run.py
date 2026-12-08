"""Per-level scores and test samples of one DDPM run, redrawn from its saved evaluation (no new sampling).

Reads runs/<run>/eval_test.json and ensemble_test.npz (eval_ddpm.py) and history.json, writes
Figures/eval_levels_h<n>_<norm>_test.png and Figures/samples_h<n>_<norm>_test.png, with short keyword titles
(input window, normalization).

Example:
    python plot_run.py --run PR0_ddpm3d_h41_C_perlev_ema200_flip_20261208_002905
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_compare import NORM_SHORT

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--n-show", type=int, default=4)
a = p.parse_args()

run_dir = f"{ROOT}/runs/{a.run}"
cfg = json.load(open(f"{run_dir}/history.json"))["config"]
res = json.load(open(f"{run_dir}/eval_test.json"))
z = np.load(f"{run_dir}/ensemble_test.npz")
ens, obs, days, lat, lev = z["ens"], z["obs"], z["day"], z["lat"], z["lev"]
n_hist, norm = cfg["n_hist"], cfg.get("norm", "per_lev")
win = f"t-{n_hist - 1} ... t ({n_hist} steps)" if n_hist > 1 else "t only (1 step)"
win_short = win.split(" (")[0]
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13})


def titles(fig, what):
    fig.suptitle(f"DDPM {what}  |  input {win_short}  |  {NORM_SHORT[norm]}", fontsize=20, fontweight="bold")
    fig.text(0.5, 0.005, f"test, {res['n_cases']} cases x {res['n_ens']} members, cos(lat) weighted  |  run {a.run}",
             ha="center", fontsize=8, color="0.4")


# ---- per-level scores
pl, c = res["per_level_coslat"], res["coslat"]
fig, axs = plt.subplots(1, 2, figsize=(12, 6.0), dpi=130, sharey=True)
axs[0].plot(pl["rmse"], lev, "o-", label=f"ensemble-mean RMSE (all levels {c['rmse']:.2f})")
axs[0].plot(pl["spread"], lev, "s--", label=f"ensemble spread (all levels {c['spread']:.2f})")
axs[0].plot(pl["clim_rmse"], lev, "k-", lw=1, label=f"climatology RMSE (all levels {c['clim_rmse']:.2f})")
axs[0].set_xlabel(r"m$^2$ s$^{-2}$")
axs[1].plot(pl["rmse_ratio"], lev, "o-", label=f"RMSE / climatology RMSE ({c['rmse_ratio']:.2f})")
axs[1].plot(pl["crps_ratio"], lev, "s--", label=f"CRPS / climatology MAE ({c['crps_ratio']:.2f})")
axs[1].set_xlabel("ratio (lower is better)")
axs[0].set_ylabel("sigma")
axs[0].invert_yaxis()
for ax in axs:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=10)
titles(fig, "scores")
fig.tight_layout(rect=(0, 0.02, 1, 1))
out = f"{ROOT}/Figures/eval_levels_h{n_hist}_{norm}_test.png"
fig.savefig(out)
print("wrote", out)

# ---- samples: truth, ensemble mean, |ensemble mean - truth|, ensemble std at evenly spaced test times.
# The error and the std share one colour scale per row, so one can see whether the spread marks the errors.
sel = np.linspace(0, len(obs) - 1, a.n_show).astype(int)
mean = ens.mean(1)
fig, axes = plt.subplots(a.n_show, 4, figsize=(17, 3.3 * a.n_show + 0.8), dpi=110, sharex=True, sharey=True,
                         layout="constrained")
for r, k in enumerate(sel):
    vmax = np.abs(obs[k]).max()
    err, sd = np.abs(mean[k] - obs[k]), ens[k].std(0, ddof=1)
    emax = float(np.percentile(np.concatenate([err.ravel(), sd.ravel()]), 99.5))
    for j, (fld, ttl) in enumerate(((obs[k], "truth"), (mean[k], "ensemble mean"),
                                    (err, "|ens. mean - truth|"), (sd, "ensemble std"))):
        ax = axes[r, j]
        if j < 2:
            cf = ax.contourf(lat, lev, fld, levels=np.linspace(-vmax, vmax, 21), cmap="RdBu_r", extend="both")
        else:
            cf = ax.contourf(lat, lev, fld, levels=np.linspace(0, emax, 11), cmap="viridis", extend="max")
        ax.set_title(f"day {days[k]:.1f}: {ttl}")
        if j in (1, 3):  # one colour bar for truth + mean, one for error + std
            cb = fig.colorbar(cf, ax=axes[r, j - 1:j + 1].tolist(), shrink=0.95, pad=0.01)
            cb.ax.tick_params(labelsize=9)
    axes[r, 0].set_ylabel("sigma")
axes[0, 0].invert_yaxis()
for ax in axes[-1]:
    ax.set_xlabel("latitude")
fig.suptitle(f"DDPM samples  |  input {win_short}  |  {NORM_SHORT[norm]}", fontsize=20, fontweight="bold")
fig.text(0.5, -0.005, f"[u'v'] in m$^2$ s$^{{-2}}$; test, {res['n_ens']} members  |  run {a.run}", ha="center",
         fontsize=8, color="0.4")
out = f"{ROOT}/Figures/samples_h{n_hist}_{norm}_test.png"
fig.savefig(out)
print("wrote", out)
