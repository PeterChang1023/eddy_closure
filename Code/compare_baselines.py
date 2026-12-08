"""Linear baselines with exactly the same input window as a DDPM run, scored on its test times.

Every method sees [u] and [T] (all 20 levels, all latitudes) at t-n_hist+1 ... t and predicts [u'v'](t):
  LR      ridge regression on the whole input window, no compression (n_hist * 2560 features).
          Small windows are solved directly; large ones (41 steps = 104,960 features) in the dual
          (kernel) form, with the kernel built on the GPU.
  EOF-LR  the same, after reducing each time step of [u],[T] to its leading K EOFs (K chosen on valid).
  LLR     local linear regression: at each (level, latitude), from [u], [T] at that grid point only.
All fit on the training period; ridge strengths and K are chosen on the validation period. Each is made
probabilistic with a Gaussian of its training residual std per grid point (closed-form CRPS).
The DDPM scores come from runs/<run>/eval_test.json (eval_ddpm.py), the same test times and conventions.

Writes runs/<run>/eval_compare_test.json.

Example (hinton):
    EDDY_ROOT=/cache/PeterChang/eddy_closure python compare_baselines.py --run <run> --threads 16
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

import ddpm_closure as dc

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--chunk", type=int, default=1000, help="time steps per chunk for LLR")
p.add_argument("--primal-max", type=int, default=12000, help="solve LR directly up to this many features")
p.add_argument("--threads", type=int, default=16)
p.add_argument("--device", default="auto")
p.add_argument("--gpu-mem-gb", type=float, default=24)
a = p.parse_args()
torch.set_num_threads(a.threads)
dev = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                   ("cpu" if a.device == "auto" else a.device))
if dev.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
T0 = time.time()


def log(*x):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *x, flush=True)


run_dir = f"{ROOT}/runs/{a.run}"
cfg = json.load(open(f"{run_dir}/history.json"))["config"]
assert cfg.get("levels"), "written for the multi-level runs"
n_hist = cfg["n_hist"]
fields = dc.load_fields(f"{ROOT}/data/{cfg['exp']}_zonal_mean_sigma.nc", spinup_steps=cfg["spinup_steps"])
lat, lev = fields["lat"], fields["lev"]
split = dc.walk_forward_split(fields["u"].shape[0], cfg.get("split_hist", n_hist), tuple(cfg["split_frac"]))
tr, va = split["train"], split["valid"]
y = fields["EMF"].astype(np.float64)                     # (time, lev, lat)
ens_file = np.load(f"{run_dir}/ensemble_test.npz")
tt = ens_file["target_index"]                            # the DDPM's test target times
obs = y[tt]
assert np.allclose(obs, ens_file["obs"], atol=1e-4), "test times do not match the DDPM evaluation"
clim = y[tr].mean(0)
shape = clim.shape
lags = np.arange(n_hist)[::-1]                           # offsets n_hist-1 ... 0: times t-n_hist+1 ... t, oldest first

# inputs z-scored like the DDPM run (per level, or one mean/std for the whole field), with training statistics
# (the window reaches back n_hist-1 steps)
t_used = np.arange(tr[0] - n_hist + 1, tr[-1] + 1)
in_norm = cfg.get("norm", "per_lev")
axes_ms = (0, 2) if in_norm == "per_lev" else (0, 1, 2)
Z = {}
for k in ("u", "T"):
    m = fields[k][t_used].mean(axes_ms, keepdims=True)
    s = fields[k][t_used].std(axes_ms, keepdims=True)
    Z[k] = ((fields[k] - m) / s).astype(np.float32)      # (time, lev, lat)

# ---- window check: every method builds its inputs from `times(idx)`
def times(idx):
    return idx[:, None] - lags[None]                     # (N, n_hist): t-n_hist+1 ... t


for name, idx in (("train", tr), ("valid", va), ("test", tt)):
    tm = times(idx)
    assert np.array_equal(tm[:, -1], idx) and np.array_equal(tm[:, 0], idx - (n_hist - 1)), name
    assert np.all(np.diff(tm, axis=1) == 1), name
    assert tm.min() >= 0, name
assert times(va).min() > tr.max() and times(tt).min() > va.max(), "inputs reach into an earlier block"
win = f"t-{n_hist - 1} ... t ({n_hist} steps)" if n_hist > 1 else "t only (1 step)"
log(f"input z-score: {in_norm}")
log(f"window {win} for all methods; train {len(tr)}, valid {len(va)}, test {len(tt)} cases")

Ytr, Yva = (y[tr] - clim).reshape(len(tr), -1), (y[va] - clim).reshape(len(va), -1)
F = np.concatenate([Z["u"].reshape(len(Z["u"]), -1), Z["T"].reshape(len(Z["T"]), -1)], 1).astype(np.float64)
fmean = F[t_used].mean(0)
F = F - fmean                                            # (time, 2560), centred with training means


def ridge_select(XtX, XtY, Xva_fn, alphas, scale, name):
    """Primal ridge for each alpha; keep the best on validation MSE; warn at the grid edge."""
    best = None
    I = np.eye(len(XtX))
    for al in alphas:
        W = np.linalg.solve(XtX + al * scale * I, XtY)
        mse = float(((Xva_fn(W) - Yva) ** 2).mean())
        log(f"   {name} alpha {al:g}: valid MSE {mse:.3f}")
        if best is None or mse < best[1]:
            best = (al, mse, W)
    if best[0] in (alphas[0], alphas[-1]):
        log(f"   WARNING: {name} best alpha {best[0]:g} is at the edge of the grid")
    return best


ALPHAS = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1)
EOF_ALPHAS = (1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0)

# ---------------------------------------------------------------- LR: whole window, no compression
n_feat = n_hist * F.shape[1]
if n_feat <= a.primal_max:
    log(f"LR: primal ridge, {n_feat} features")
    def lr_feats(idx):
        return F[times(idx)].reshape(len(idx), -1)
    Xtr = lr_feats(tr)
    XtX, XtY = Xtr.T @ Xtr, Xtr.T @ Ytr
    lr_alpha, _, W = ridge_select(XtX, XtY, lambda W: lr_feats(va) @ W, ALPHAS, np.trace(XtX) / n_feat, "LR")
    pred_tr, mu_lr = Xtr @ W, lr_feats(tt) @ W
    del Xtr, XtX, XtY
else:
    # dual form: W = X^T (K + lam I)^-1 Y with K = X X^T = sum over lags of F[t-l] F[t-l]^T
    log(f"LR: dual (kernel) ridge, {n_feat} features, kernel {len(tr)} x {len(tr)} on {dev}")
    Fg = torch.from_numpy(F).to(dev)
    K = torch.zeros(len(tr), len(tr), dtype=torch.float64, device=dev)
    Kva = torch.zeros(len(va), len(tr), dtype=torch.float64, device=dev)
    Kte = torch.zeros(len(tt), len(tr), dtype=torch.float64, device=dev)
    for l in lags:
        A = Fg[torch.from_numpy(tr - l).to(dev)]
        K.addmm_(A, A.T)
        Kva.addmm_(Fg[torch.from_numpy(va - l).to(dev)], A.T)
        Kte.addmm_(Fg[torch.from_numpy(tt - l).to(dev)], A.T)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    K, Kva, Kte = K.cpu(), Kva.cpu(), Kte.cpu()
    del Fg, A
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    log("   kernel done")
    Yt = torch.from_numpy(Ytr)
    scale = float(K.diagonal().mean())
    best = None
    for al in ALPHAS:
        lam = al * scale
        K.diagonal().add_(lam)
        L, info = torch.linalg.cholesky_ex(K)
        K.diagonal().sub_(lam)
        if int(info) != 0:
            log(f"   LR alpha {al:g}: Cholesky failed, skipped")
            continue
        C = torch.cholesky_solve(Yt, L)                  # dual coefficients (n_train, 1280)
        del L
        mse = float((((Kva @ C).numpy() - Yva) ** 2).mean())
        log(f"   LR alpha {al:g}: valid MSE {mse:.3f}")
        if best is None or mse < best[1]:
            best = (al, mse, C)
    if best[0] in (ALPHAS[0], ALPHAS[-1]):
        log(f"   WARNING: LR best alpha {best[0]:g} is at the edge of the grid")
    lr_alpha, _, C = best
    pred_tr, mu_lr = (K @ C).numpy(), (Kte @ C).numpy()
    del K, Kva, Kte, C
sig_lr = (pred_tr - Ytr).std(0).reshape(shape)
mu_lr = clim + mu_lr.reshape(obs.shape)
del pred_tr

# ---------------------------------------------------------------- EOF-LR
log("EOF-LR: EOFs of the training [u],[T] fields")
Ft = F[t_used]
evals, evecs = np.linalg.eigh(Ft.T @ Ft / len(Ft))
order = np.argsort(evals)[::-1]
evals, evecs = evals[order], evecs[:, order]
expl = np.cumsum(evals) / evals.sum()
Ks = (20, 40, 80, 160)
log("   variance explained by", dict(zip(Ks, [round(float(expl[n - 1]), 3) for n in Ks])))
P = (F @ evecs[:, :max(Ks)]) / np.sqrt(evals[:max(Ks)])  # unit-variance PCs (time, 160)
best = None
for K_ in Ks:
    def feats(idx, K_=K_):
        return P[:, :K_][times(idx)].reshape(len(idx), -1)
    Xtr = feats(tr)
    XtX, XtY = Xtr.T @ Xtr, Xtr.T @ Ytr
    log(f"   K = {K_} EOFs ({n_hist * K_} features)")
    b = ridge_select(XtX, XtY, lambda W: feats(va) @ W, EOF_ALPHAS, np.trace(XtX) / len(XtX), f"EOF-LR K={K_}")
    if best is None or b[1] < best[2]:
        best = (K_, b[0], b[1], b[2], feats)
eof_K, eof_alpha, _, W_eof, eof_feats = best
sig_eof = (eof_feats(tr) @ W_eof - Ytr).std(0).reshape(shape)
mu_eof = clim + (eof_feats(tt) @ W_eof).reshape(obs.shape)
del P

# ---------------------------------------------------------------- LLR: per grid point
def llr_features(idx):
    """(N, 2*n_hist+1, lev, lat): u and T over the window at each grid point, and a constant."""
    tm = times(idx)
    return np.concatenate([Z["u"][tm], Z["T"][tm], np.ones((len(idx), 1) + shape, np.float32)], 1)


log("LLR: normal equations per grid point")
nf = 2 * n_hist + 1
XtX = np.zeros(shape + (nf, nf))
XtY = np.zeros(shape + (nf,))
for k in range(0, len(tr), a.chunk):
    idx = tr[k:k + a.chunk]
    Xg = np.ascontiguousarray(llr_features(idx).astype(np.float64).transpose(2, 3, 0, 1)).reshape(-1, len(idx), nf)
    Yg = (y[idx] - clim).reshape(len(idx), -1).T[:, :, None]
    XtX += (Xg.transpose(0, 2, 1) @ Xg).reshape(shape + (nf, nf))
    XtY += (Xg.transpose(0, 2, 1) @ Yg)[..., 0].reshape(shape + (nf,))
scale = np.trace(XtX, axis1=-2, axis2=-1)[..., None, None] / nf


def llr_predict(W, idx):
    out = np.empty((len(idx),) + shape)
    for k in range(0, len(idx), a.chunk):
        X = llr_features(idx[k:k + a.chunk]).astype(np.float64)
        Xg = np.ascontiguousarray(X.transpose(2, 3, 0, 1)).reshape(-1, len(X), nf)
        out[k:k + a.chunk] = (Xg @ W.reshape(-1, nf, 1))[..., 0].T.reshape((len(X),) + shape)
    return out


best = None
LLR_ALPHAS = (0.0, 1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
for al in LLR_ALPHAS:
    W = np.linalg.solve(XtX + al * scale * np.eye(nf), XtY[..., None])[..., 0]
    mse = float(((llr_predict(W, va) - (y[va] - clim)) ** 2).mean())
    log(f"   LLR alpha {al:g}: valid MSE {mse:.3f}")
    if best is None or mse < best[1]:
        best = (al, mse, W)
if best[0] in (LLR_ALPHAS[0], LLR_ALPHAS[-1]):
    log(f"   WARNING: LLR best alpha {best[0]:g} is at the edge of the grid")
llr_alpha, _, W_llr = best
sig_llr = (llr_predict(W_llr, tr) - (y[tr] - clim)).std(0)
mu_llr = clim + llr_predict(W_llr, tt)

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


res = {"run": a.run, "n_hist": n_hist, "window": win, "norm": in_norm, "target": cfg.get("target", "full"), "n_cases": int(len(tt)), "lev": np.asarray(lev).tolist(),
       "settings": {"LR_alpha": lr_alpha, "LR_features": n_feat, "EOF_K": eof_K, "EOF_alpha": eof_alpha,
                    "LLR_alpha": llr_alpha}}
for name, (mu, sig) in {"LR": (mu_lr, sig_lr), "EOF-LR": (mu_eof, sig_eof), "LLR": (mu_llr, sig_llr)}.items():
    res[name] = {"coslat": score(mu, sig, True, (0, 1, 2)), "equal": score(mu, sig, False, (0, 1, 2)),
                 "per_level_coslat": score(mu, sig, True, (0, 2))}
ddpm = json.load(open(f"{run_dir}/eval_test.json"))
res["DDPM"] = {k: ddpm[k] for k in ("coslat", "equal", "per_level_coslat")}
with open(f"{run_dir}/eval_compare_test.json", "w") as f:
    json.dump(res, f, indent=1)
log("settings", res["settings"])
for name in ("DDPM", "LR", "EOF-LR", "LLR"):
    c = res[name]["coslat"]
    log(f"{name:6s} RMSE {c['rmse']:.2f} ({c['rmse_ratio']:.3f} of clim)  CRPS {c['crps']:.2f} "
        f"({c['crps_ratio']:.3f} of clim MAE)  spread/skill {c['spread_skill']:.2f}")
log("done")
