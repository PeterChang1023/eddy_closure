"""Per-level scores and test samples of one DDPM run, redrawn from its saved evaluation (no new sampling).

Reads runs/<run>/eval_test.json and ensemble_test.npz (eval_ddpm.py) and history.json, writes
Figures/eval_levels_h<n>_<norm>_test.png and Figures/samples_h<n>_<norm>_test.png, with large titles that
say the input window and how the mean/std normalization was done.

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

from plot_compare import NORM_SHORT, NORM_TEXT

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
head = f"DDPM, input [u], [T] at {win}    |    {NORM_SHORT[norm]}"
sub = (f"{NORM_TEXT[norm]}; [u], [T] and [u'v'] all z-scored this way\n"
       f"test, {res['n_cases']} cases x {res['n_ens']} members, cos(lat) weighted")
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "axes.titlesize": 13})


def titles(fig, top, extra=""):
    fig.suptitle(head, fontsize=18, fontweight="bold", y=0.985)
    fig.text(0.5, top, sub + extra, ha="center", va="top", fontsize=11.5)
    fig.text(0.5, 0.005, f"run {a.run}", ha="center", fontsize=8, color="0.4")


# ---- per-level scores
pl, c = res["per_level_coslat"], res["coslat"]
fig, axs = plt.subplots(1, 2, figsize=(12, 6.6), dpi=130, sharey=True)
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
titles(fig, 0.91)
fig.tight_layout(rect=(0, 0.02, 1, 0.885))
out = f"{ROOT}/Figures/eval_levels_h{n_hist}_{norm}_test.png"
fig.savefig(out)
print("wrote", out)

# ---- samples: truth, ensemble mean, one member, ensemble std at evenly spaced test times
sel = np.linspace(0, len(obs) - 1, a.n_show).astype(int)
mean = ens.mean(1)
fig, axes = plt.subplots(a.n_show, 4, figsize=(17, 3.3 * a.n_show + 1.6), dpi=110, sharex=True, sharey=True)
for r, k in enumerate(sel):
    vmax = np.abs(obs[k]).max()
    lv = np.linspace(-vmax, vmax, 21)
    for j, (fld, ttl) in enumerate(((obs[k], "truth"), (mean[k], "ensemble mean"),
                                    (ens[k, 0], "one member"), (ens[k].std(0), "ensemble std"))):
        ax = axes[r, j]
        cf = ax.contourf(lat, lev, fld, levels=lv if j < 3 else 11, cmap="RdBu_r" if j < 3 else "viridis",
                         extend="both")
        ax.set_title(f"day {days[k]:.1f}: {ttl}")
        cb = fig.colorbar(cf, ax=ax)
        cb.ax.tick_params(labelsize=9)
    axes[r, 0].set_ylabel("sigma")
axes[0, 0].invert_yaxis()
for ax in axes[-1]:
    ax.set_xlabel("latitude")
titles(fig, 0.958, "\n[u'v'] in m$^2$ s$^{-2}$; colour range of each row set by its truth")
fig.tight_layout(rect=(0, 0.01, 1, 0.935))
out = f"{ROOT}/Figures/samples_h{n_hist}_{norm}_test.png"
fig.savefig(out)
print("wrote", out)
