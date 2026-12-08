"""Simple baselines for the eddy-closure DDPM, scored on the same test times and with the same metrics.

Baselines (fit on the training period only, each per grid point (level, latitude)):
  AR1   [u'v'](t) - c = phi * ([u'v'](t-1) - c) + noise, c = training mean. Uses the *previous*
        [u'v'] (6 h earlier), which the DDPM never sees: it is a persistence-type reference.
  LR    ridge regression from the same kind of input the DDPM gets, [u] and [T] at time t (all levels
        and latitudes, z-scored), to [u'v'](t); ridge strength chosen on the validation period.
Each is made probabilistic with a Gaussian whose variance is its training-period residual variance
at that grid point, so its CRPS (closed form) is comparable with the ensemble CRPS of the DDPM.

Scored at the 300 test times stored in runs/<run>/ensemble_test.npz (from eval_ddpm.py), with the
same cos(lat)-weighted and equal-weighted averages and the same (level, latitude) climatology.
Writes runs/<run>/eval_baselines_test.json and Figures/baselines_test_<run>.png.

Example (on lorenz):
    OMP_NUM_THREADS=8 taskset -c 0-7 python baselines.py --run PR0_ddpm3d_h41_C_perlev_ema200_flip_20261208_002905
"""
import argparse
import json
import os
import math

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import ddpm_closure as dc

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")  # hinton: /cache/PeterChang/eddy_closure
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
a = p.parse_args()

run_dir = f"{ROOT}/runs/{a.run}"
cfg = json.load(open(f"{run_dir}/history.json"))["config"]
assert cfg.get("levels"), "baselines.py is written for the multi-level runs"
n_hist = cfg["n_hist"]
fields = dc.load_fields(f"{ROOT}/data/{cfg['exp']}_zonal_mean_sigma.nc", spinup_steps=cfg["spinup_steps"])
lat, lev = fields["lat"], fields["lev"]
split = dc.walk_forward_split(fields["u"].shape[0], n_hist, tuple(cfg["split_frac"]))
y = fields["EMF"].astype(np.float64)                     # (time, lev, lat)
ens_file = np.load(f"{run_dir}/ensemble_test.npz")
tt = ens_file["target_index"]                            # the 300 test target times
obs = y[tt]
assert np.allclose(obs, ens_file["obs"], atol=1e-4), "test times do not match the DDPM evaluation"
tr = split["train"]
clim = y[tr].mean(0)

# ---------------------------------------------------------------- AR1 per grid point
x0, x1 = y[tr[1:] - 1] - clim, y[tr[1:]] - clim          # pairs (t-1, t), both inside training
phi = (x0 * x1).sum(0) / (x0 * x0).sum(0)
sig_ar1 = (x1 - phi * x0).std(0)
mu_ar1 = clim + phi * (y[tt - 1] - clim)
print("AR1 phi range", float(phi.min()), float(phi.max()), "median", float(np.median(phi)), flush=True)

# ---------------------------------------------------------------- ridge regression from [u],[T] at t
def feats(idx):
    u = (fields["u"][idx] - fields["u"][tr].mean(0)) / fields["u"][tr].std(0)
    T = (fields["T"][idx] - fields["T"][tr].mean(0)) / fields["T"][tr].std(0)
    return np.concatenate([u.reshape(len(idx), -1), T.reshape(len(idx), -1)], 1).astype(np.float64)


Xtr, Ytr = feats(tr), (y[tr] - clim).reshape(len(tr), -1)
Xva, Yva = feats(split["valid"]), (y[split["valid"]] - clim).reshape(len(split["valid"]), -1)
XtX, XtY = Xtr.T @ Xtr, Xtr.T @ Ytr
best = None
for alpha in (1e0, 1e1, 1e2, 1e3, 1e4, 1e5):
    W = np.linalg.solve(XtX + alpha * np.eye(len(XtX)), XtY)
    mse = float(((Xva @ W - Yva) ** 2).mean())
    print(f"ridge alpha {alpha:g}: valid MSE {mse:.3f}", flush=True)
    if best is None or mse < best[1]:
        best = (alpha, mse, W)
alpha, _, W = best
sig_lr = (Xtr @ W - Ytr).std(0).reshape(clim.shape)
mu_lr = clim + (feats(tt) @ W).reshape(obs.shape)

# ---------------------------------------------------------------- scoring (same conventions as eval_ddpm.py)
w = np.cos(np.deg2rad(lat))
w = w / w.mean()
erf = np.vectorize(math.erf)


def crps_gauss(mu, sig, o):
    z = (o - mu) / sig
    Phi = 0.5 * (1 + erf(z / np.sqrt(2)))
    pdf = np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)
    return sig * (z * (2 * Phi - 1) + 2 * pdf - 1 / np.sqrt(np.pi))


def score(mu, sig, weighted, axes):
    wm = (lambda x: (x * w).mean(axes)) if weighted else (lambda x: x.mean(axes))
    sig = np.broadcast_to(sig, obs.shape)
    r = np.sqrt(wm((mu - obs) ** 2))
    cr = wm(crps_gauss(mu, sig, obs))
    sp = np.sqrt(wm(sig ** 2))
    cl = np.sqrt(wm((obs - clim) ** 2))
    ca = wm(np.abs(obs - clim))
    d = {"rmse": r, "crps": cr, "spread": sp, "spread_skill": sp / r, "clim_rmse": cl, "clim_mae": ca,
         "rmse_ratio": r / cl, "crps_ratio": cr / ca}
    return {k: (np.round(v, 4).tolist() if np.ndim(v) else round(float(v), 4)) for k, v in d.items()}


res = {"run": a.run, "n_cases": int(len(tt)), "ridge_alpha": alpha,
       "notes": {"AR1": "uses [u'v'] at t-1 (6 h earlier), which the DDPM does not see",
                 "LR": "ridge regression from z-scored [u],[T] at time t (all levels, latitudes)"}}
for name, mu, sig in (("AR1", mu_ar1, sig_ar1), ("LR", mu_lr, sig_lr)):
    res[name] = {"coslat": score(mu, sig, True, (0, 1, 2)), "equal": score(mu, sig, False, (0, 1, 2)),
                 "per_level_coslat": score(mu, sig, True, (0, 2))}
ddpm = json.load(open(f"{run_dir}/eval_test.json"))
res["DDPM"] = {"coslat": ddpm["coslat"], "equal": ddpm["equal"], "per_level_coslat": ddpm["per_level_coslat"]}
with open(f"{run_dir}/eval_baselines_test.json", "w") as f:
    json.dump(res, f, indent=1)
for name in ("DDPM", "AR1", "LR"):
    c = res[name]["coslat"]
    print(f"{name:5s} RMSE {c['rmse']:.2f} ({c['rmse_ratio']:.3f} of clim)  CRPS {c['crps']:.2f} "
          f"({c['crps_ratio']:.3f} of clim MAE)  spread/skill {c['spread_skill']:.2f}", flush=True)

fig, axs = plt.subplots(1, 2, figsize=(9, 4), dpi=130, sharey=True)
for name, mk in (("DDPM", "o-"), ("AR1", "s--"), ("LR", "^:")):
    pl = res[name]["per_level_coslat"]
    axs[0].plot(pl["rmse_ratio"], lev, mk, label=name)
    axs[1].plot(pl["crps_ratio"], lev, mk, label=name)
axs[0].set_xlabel("RMSE / climatology RMSE")
axs[1].set_xlabel("CRPS / climatology MAE")
axs[0].set_ylabel("sigma")
axs[0].invert_yaxis()
for ax in axs:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
fig.suptitle(f"test, {len(tt)} cases, cos(lat) weighted (lower is better)\n{a.run}", fontsize=8)
fig.tight_layout()
fig.savefig(f"{ROOT}/Figures/baselines_test_{a.run}.png")
print("done", flush=True)
