"""Linear baselines for the eddy-closure DDPM, scored on the same test times with the same metrics.

Main baselines use exactly the DDPM's input: [u] and [T] at t-40 ... t (41 steps), and predict [u'v'](t).
All are fit on the training period; ridge strengths (and the EOF count) are chosen on the validation period.
  LLR     local linear regression: at each (level, latitude), [u'v'](t) from [u], [T] at that same grid
          point over the 41-step window (82 features + intercept).
  EOF-LR  full-field regression: [u], [T] (all levels and latitudes, z-scored per level) are reduced to
          their leading K EOFs (spatial patterns of the training period); the K principal components at
          each of the 41 window steps (41*K features) predict the whole [u'v'](t) field by ridge regression.
References (not the same input as the DDPM, kept for comparison):
  LR-t    ridge regression from [u], [T] at time t only (all levels and latitudes).
  AR1     [u'v'](t) from [u'v'](t-1) at each grid point (uses past [u'v'], which the DDPM never sees).
Each baseline is made probabilistic with a Gaussian whose variance is its training residual variance at
that grid point, so its CRPS (closed form) can be compared with the DDPM ensemble CRPS.

Scored at the test times in runs/<run>/ensemble_test.npz (from eval_ddpm.py), cos(lat)-weighted and
equal-weighted, with the (level, latitude) training-period climatology.
Writes runs/<run>/eval_baselines_test.json and Figures/baselines_test_<run>.png.

Example:
    OMP_NUM_THREADS=16 python baselines.py --run PR0_ddpm3d_h41_C_perlev_ema200_flip_20261208_002905
"""
import argparse
import json
import math
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import ddpm_closure as dc

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")  # hinton: /cache/PeterChang/eddy_closure
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--chunk", type=int, default=1000, help="time steps per chunk when building window features")
a = p.parse_args()
T0 = time.time()


def log(*x):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *x, flush=True)


run_dir = f"{ROOT}/runs/{a.run}"
cfg = json.load(open(f"{run_dir}/history.json"))["config"]
assert cfg.get("levels"), "baselines.py is written for the multi-level runs"
n_hist = cfg["n_hist"]
fields = dc.load_fields(f"{ROOT}/data/{cfg['exp']}_zonal_mean_sigma.nc", spinup_steps=cfg["spinup_steps"])
lat, lev = fields["lat"], fields["lev"]
split = dc.walk_forward_split(fields["u"].shape[0], n_hist, tuple(cfg["split_frac"]))
tr, va = split["train"], split["valid"]
y = fields["EMF"].astype(np.float64)                     # (time, lev, lat)
ens_file = np.load(f"{run_dir}/ensemble_test.npz")
tt = ens_file["target_index"]                            # the DDPM's test target times
obs = y[tt]
assert np.allclose(obs, ens_file["obs"], atol=1e-4), "test times do not match the DDPM evaluation"
clim = y[tr].mean(0)
shape = clim.shape
lags = np.arange(n_hist)[::-1]                           # window t-40 ... t: offsets 40 ... 0, oldest first

# inputs z-scored per level with training statistics (the window touches t-40 for the first target)
t_used = np.arange(tr[0] - n_hist + 1, tr[-1] + 1)
Z = {}
for k in ("u", "T"):
    m = fields[k][t_used].mean((0, 2), keepdims=True)
    s = fields[k][t_used].std((0, 2), keepdims=True)
    Z[k] = ((fields[k] - m) / s).astype(np.float32)      # (time, lev, lat)


def window_check(idx):
    """Inputs of target t are times t-40 ... t, in that order."""
    t = int(idx[0])
    times = idx[:1, None] - lags[None]
    assert times[0, 0] == t - (n_hist - 1) and times[0, -1] == t, "window wrong"


for name, idx in (("train", tr), ("valid", va), ("test", tt)):
    window_check(idx)
log(f"window t-{n_hist - 1} ... t ({n_hist} steps) for all baselines")


def ridge_select(XtX, XtY, Xva_fn, Yva, alphas, scale):
    """Solve (XtX + alpha*scale*I) W = XtY for each alpha; keep the best on validation MSE.
    Warns when the best alpha is at the edge of the grid."""
    best = None
    I = np.eye(len(XtX))
    for al in alphas:
        W = np.linalg.solve(XtX + al * scale * I, XtY)
        mse = float(((Xva_fn(W) - Yva) ** 2).mean())
        log(f"   alpha {al:g}: valid MSE {mse:.3f}")
        if best is None or mse < best[1]:
            best = (al, mse, W)
    if best[0] in (alphas[0], alphas[-1]):
        log(f"   WARNING: best alpha {best[0]:g} is at the edge of the grid")
    return best


# ---------------------------------------------------------------- LLR: local linear regression per grid point
def llr_features(idx):
    """(N, 83, lev, lat): u at 41 steps, T at 41 steps, and a constant."""
    times = idx[:, None] - lags[None]                    # (N, 41)
    X = np.concatenate([Z["u"][times], Z["T"][times], np.ones((len(idx), 1) + shape, np.float32)], 1)
    return X


log("LLR: accumulating normal equations")
nf = 2 * n_hist + 1
XtX = np.zeros(shape + (nf, nf))
XtY = np.zeros(shape + (nf,))
for k in range(0, len(tr), a.chunk):
    idx = tr[k:k + a.chunk]
    X = llr_features(idx).astype(np.float64)
    # contiguous copy: a strided view here makes numpy skip BLAS (75 s instead of 0.4 s per chunk)
    Xg = np.ascontiguousarray(X.transpose(2, 3, 0, 1)).reshape(-1, len(idx), nf)  # (grid, n, feature)
    Yg = (y[idx] - clim).reshape(len(idx), -1).T[:, :, None]            # (grid, n, 1)
    XtX += (Xg.transpose(0, 2, 1) @ Xg).reshape(shape + (nf, nf))       # batched BLAS
    XtY += (Xg.transpose(0, 2, 1) @ Yg)[..., 0].reshape(shape + (nf,))
scale = np.trace(XtX, axis1=-2, axis2=-1)[..., None, None] / nf  # per grid point


def llr_predict(W, idx):
    out = np.empty((len(idx),) + shape)
    for k in range(0, len(idx), a.chunk):
        X = llr_features(idx[k:k + a.chunk]).astype(np.float64)
        Xg = np.ascontiguousarray(X.transpose(2, 3, 0, 1)).reshape(-1, len(X), nf)  # (grid, n, feature)
        out[k:k + a.chunk] = (Xg @ W.reshape(-1, nf, 1))[..., 0].T.reshape((len(X),) + shape)
    return out


best = None
for al in (1e-9, 1e-8, 1e-7, 1e-6, 1e-5):
    W = np.linalg.solve(XtX + al * scale * np.eye(nf), XtY[..., None])[..., 0]
    mse = float(((llr_predict(W, va) - (y[va] - clim)) ** 2).mean())
    log(f"   LLR alpha {al:g}: valid MSE {mse:.3f}")
    if best is None or mse < best[1]:
        best = (al, mse, W)
llr_alpha, _, W_llr = best
res_tr = llr_predict(W_llr, tr) - (y[tr] - clim)
sig_llr = res_tr.std(0)
mu_llr = clim + llr_predict(W_llr, tt)
del XtX, XtY, res_tr

# ---------------------------------------------------------------- EOF-LR: EOFs of [u],[T], then ridge on the window
log("EOF-LR: EOFs of the training [u],[T] fields")
F = np.concatenate([Z["u"].reshape(len(Z["u"]), -1), Z["T"].reshape(len(Z["T"]), -1)], 1)  # (time, 2560)
Ftr = F[t_used].astype(np.float64)
fmean = Ftr.mean(0)
C = (Ftr - fmean).T @ (Ftr - fmean) / len(Ftr)
evals, evecs = np.linalg.eigh(C)
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:, order]
expl = np.cumsum(evals) / evals.sum()
log("   variance explained by 20/40/80/160 EOFs:", [round(float(expl[n - 1]), 3) for n in (20, 40, 80, 160)])
PC_all = ((F.astype(np.float64) - fmean) @ evecs[:, :160]).astype(np.float64)  # (time, 160)
Ytr, Yva = (y[tr] - clim).reshape(len(tr), -1), (y[va] - clim).reshape(len(va), -1)
best = None
for K in (20, 40, 80, 160):
    def feats(idx, K=K):
        P = PC_all[:, :K] / np.sqrt(evals[:K])               # unit-variance PCs
        times = idx[:, None] - lags[None]
        return P[times].reshape(len(idx), -1)                # (N, 41*K)
    Xtr = feats(tr)
    XtXe, XtYe = Xtr.T @ Xtr, Xtr.T @ Ytr
    sc = np.trace(XtXe) / len(XtXe)
    log(f"   K = {K} EOFs ({41 * K} features)")
    b = ridge_select(XtXe, XtYe, lambda W: feats(va) @ W, Yva, (1e-6, 1e-5, 1e-4, 1e-3, 1e-2), sc)
    if best is None or b[1] < best[2]:  # compare validation MSE
        best = (K, b[0], b[1], b[2], feats)
eof_K, eof_alpha, _, W_eof, eof_feats = best
sig_eof = (eof_feats(tr) @ W_eof - Ytr).std(0).reshape(shape)
mu_eof = clim + (eof_feats(tt) @ W_eof).reshape(obs.shape)

# ---------------------------------------------------------------- references: LR at t only, AR1 of [u'v']
log("LR-t: ridge from [u],[T] at time t only")
Xtr, Xva = F[tr].astype(np.float64), F[va].astype(np.float64)
XtXt, XtYt = Xtr.T @ Xtr, Xtr.T @ Ytr
b = ridge_select(XtXt, XtYt, lambda W: Xva @ W, Yva, (1e-3, 1e-2, 1e-1, 1e0, 1e1), 1.0)
lrt_alpha, W_lrt = b[0], b[2]
sig_lrt = (Xtr @ W_lrt - Ytr).std(0).reshape(shape)
mu_lrt = clim + (F[tt].astype(np.float64) @ W_lrt).reshape(obs.shape)

x0, x1 = y[tr[1:] - 1] - clim, y[tr[1:]] - clim
phi = (x0 * x1).sum(0) / (x0 * x0).sum(0)
sig_ar1 = (x1 - phi * x0).std(0)
mu_ar1 = clim + phi * (y[tt - 1] - clim)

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


models = {"LLR": (mu_llr, sig_llr), "EOF-LR": (mu_eof, sig_eof), "LR-t": (mu_lrt, sig_lrt), "AR1": (mu_ar1, sig_ar1)}
res = {"run": a.run, "n_cases": int(len(tt)), "window": f"t-{n_hist - 1} ... t ({n_hist} steps)",
       "settings": {"LLR_alpha": llr_alpha, "EOF_K": eof_K, "EOF_alpha": eof_alpha, "LR_t_alpha": lrt_alpha},
       "notes": {"LLR": "local linear regression, same input window as the DDPM, per (level, latitude)",
                 "EOF-LR": "ridge on the leading EOF principal components of [u],[T] over the same window",
                 "LR-t": "reference: [u],[T] at time t only",
                 "AR1": "reference: [u'v'] at t-1 (not available to the DDPM)"}}
for name, (mu, sig) in models.items():
    res[name] = {"coslat": score(mu, sig, True, (0, 1, 2)), "equal": score(mu, sig, False, (0, 1, 2)),
                 "per_level_coslat": score(mu, sig, True, (0, 2))}
ddpm = json.load(open(f"{run_dir}/eval_test.json"))
res["DDPM"] = {"coslat": ddpm["coslat"], "equal": ddpm["equal"], "per_level_coslat": ddpm["per_level_coslat"]}
with open(f"{run_dir}/eval_baselines_test.json", "w") as f:
    json.dump(res, f, indent=1)
log("settings", res["settings"])
for name in ("DDPM", "LLR", "EOF-LR", "LR-t", "AR1"):
    c = res[name]["coslat"]
    log(f"{name:6s} RMSE {c['rmse']:.2f} ({c['rmse_ratio']:.3f} of clim)  CRPS {c['crps']:.2f} "
        f"({c['crps_ratio']:.3f} of clim MAE)  spread/skill {c['spread_skill']:.2f}")

fig, axs = plt.subplots(1, 2, figsize=(9.5, 4.2), dpi=130, sharey=True)
for name, mk in (("DDPM", "o-"), ("LLR", "s-"), ("EOF-LR", "^-"), ("LR-t", "v:"), ("AR1", "x--")):
    pl = res[name]["per_level_coslat"]
    axs[0].plot(pl["rmse_ratio"], lev, mk, label=name, ms=4)
    axs[1].plot(pl["crps_ratio"], lev, mk, label=name, ms=4)
axs[0].set_xlabel("RMSE / climatology RMSE")
axs[1].set_xlabel("CRPS / climatology MAE")
axs[0].set_ylabel("sigma")
axs[0].invert_yaxis()
for ax in axs:
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
fig.suptitle(f"test, {len(tt)} cases, cos(lat) weighted (lower is better). DDPM, LLR, EOF-LR: input t-40 ... t; "
             f"LR-t: t only; AR1: [u'v'] at t-1\n{a.run}", fontsize=7)
fig.tight_layout()
fig.savefig(f"{ROOT}/Figures/baselines_test_{a.run}.png")
log("done")
