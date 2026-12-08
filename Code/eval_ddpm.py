"""Ensemble evaluation of a trained eddy-closure DDPM run (test or valid period).

Rebuilds the data, split and normalization from runs/<run>/history.json, loads best.pt (or --ckpt),
draws an ensemble with the DDIM sampler and scores it in physical units (m^2 s^-2).

Scores (each both cos(lat)-weighted and equal-weighted; sigma levels are evenly spaced, so equal
weight over levels is the same as delta-sigma (mass) weighting):
  rmse          ensemble-mean RMSE
  crps          fair ensemble CRPS, averaged over grid points
  spread        sqrt(mean ensemble variance); spread_skill = spread * sqrt((m+1)/m) / rmse (1 = ideal)
  clim_rmse     RMSE of the climatology, i.e. the training-period time mean at each (level, latitude)
  clim_mae      MAE of that climatology (the CRPS of a deterministic climatology forecast)
  rmse_ratio    rmse / clim_rmse;  crps_ratio = crps / clim_mae
plus the same quantities for each level. The ensemble is saved (ensemble_<split>.npz) so it can be
re-scored without sampling again.

Example (on lorenz):
    taskset -c 0-15 python eval_ddpm.py --run PR0_ddpm3d_h41_C_perlev_ema200_flip_20261208_002905 \
        --split test --cases 300 --ens 16 --threads 16 --batch 512
    python eval_ddpm.py --run ... --time-batches 256,512,1024   # timing only, no scoring
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import matplotlib.pyplot as plt

import ddpm_closure as dc

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")  # hinton: /cache/PeterChang/eddy_closure

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ckpt", default="best.pt")
p.add_argument("--split", default="test", choices=("test", "valid"))
p.add_argument("--cases", type=int, default=300)
p.add_argument("--ens", type=int, default=16)
p.add_argument("--sample-steps", type=int, default=100)
p.add_argument("--batch", type=int, default=512, help="samples (cases x members) per sampler call")
p.add_argument("--device", default="auto", help="auto (cuda if available), cpu or cuda")
p.add_argument("--gpu-mem-gb", type=float, default=24, help="cap on this process's GPU memory (shared GPU)")
p.add_argument("--threads", type=int, default=16)
p.add_argument("--seed", type=int, default=1)
p.add_argument("--time-batches", default="", help="comma list of batch sizes: time the sampler only")
a = p.parse_args()

torch.set_num_threads(a.threads)
device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                      ("cpu" if a.device == "auto" else a.device))
if device.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
print("device", device, flush=True)
run_dir = f"{ROOT}/runs/{a.run}"
cfg = json.load(open(f"{run_dir}/history.json"))["config"]
levels = cfg.get("levels", False)
n_hist = cfg["n_hist"]

# ---- data, split, normalization exactly as in training
data_file = f"{cfg['exp']}_zonal_mean_sigma.nc" if levels else f"{cfg['exp']}_barotropic_zonal_mean.nc"
fields = dc.load_fields(f"{ROOT}/data/{data_file}", spinup_steps=cfg["spinup_steps"])
lat, days = fields["lat"], fields["time"]
n_time = fields["u"].shape[0]
split = dc.walk_forward_split(n_time, cfg.get("split_hist", n_hist), tuple(cfg["split_frac"]))
emf_full = fields["EMF"]                      # scoring is always on the full [u'v']
emf_clim = 0.0
if cfg.get("target", "full") == "anomaly":    # the model generates [u'v'] minus this climatology
    emf_clim = fields["EMF"][split["train"]].mean(0, dtype=np.float64).astype(np.float32)
    assert np.allclose(emf_clim, np.load(f"{run_dir}/emf_climatology.npy"), atol=1e-4), "climatology differs"
    fields = dict(fields, EMF=fields["EMF"] - emf_clim)
    print("target: anomaly; the training climatology is added back before scoring", flush=True)
norm = dc.Normalizer(per_lev=(cfg.get("norm") == "per_lev")).fit(fields, split["train"], n_hist)
saved = json.load(open(f"{run_dir}/normalization.json"))
for k in ("u", "T", "EMF"):  # must match what the model was trained with
    assert np.allclose(np.ravel(saved[k][0]), np.ravel(norm.stats[k][0]), rtol=1e-5, atol=1e-5), k
    assert np.allclose(np.ravel(saved[k][1]), np.ravel(norm.stats[k][1]), rtol=1e-5, atol=1e-5), k
fields_n = {k: norm.transform(k, fields[k]).astype(np.float32) for k in ("u", "T", "EMF")}
ds = dc.ClosureDataset(fields_n, split[a.split], n_hist)

# window check on this split (no flip at evaluation)
idx = split[a.split]
for i in (0, len(idx) // 2, len(idx) - 1):
    t = int(idx[i])
    c, y = ds[i]
    assert np.array_equal(c[:n_hist].numpy(), fields_n["u"][t - n_hist + 1:t + 1])
    assert np.array_equal(c[n_hist:].numpy(), fields_n["T"][t - n_hist + 1:t + 1])
    assert np.array_equal(y[0].numpy(), fields_n["EMF"][t])
print(f"window check OK: {a.split} first target day {days[idx[0]]:.2f}, inputs days "
      f"{days[idx[0] - n_hist + 1]:.2f} ... {days[idx[0]]:.2f} ({n_hist} steps)", flush=True)

shape = tuple(ds[0][1].shape[1:])
model = dc.UNet1D(cond_ch=2 * n_hist, base=cfg["base_channels"], dim=2 if levels else 1).to(device)
model.load_state_dict(torch.load(f"{run_dir}/{a.ckpt}", map_location=device))
model.eval()
diff = dc.Diffusion(cfg["diffusion_steps"])

# ---- timing only
if a.time_batches:
    for b in [int(x) for x in a.time_batches.split(",")]:
        cond = torch.stack([ds[i][0] for i in range(min(b, len(ds)))])
        cond = cond.repeat(int(np.ceil(b / len(cond))), *[1] * (cond.dim() - 1))[:b].to(device)
        diff.sample_fast(model, cond, shape, n_steps=2)  # warm-up
        t0 = time.time()
        diff.sample_fast(model, cond, shape, n_steps=5)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / 5
        total = a.cases * a.ens * a.sample_steps
        print(f"batch {b:5d}: {dt:6.2f} s per denoising step, {b / dt:7.0f} sample-steps/s "
              f"-> {total / (b / dt) / 60:5.1f} min for {a.cases} cases x {a.ens} members x {a.sample_steps} steps",
              flush=True)
    raise SystemExit

# ---- sample the ensemble, conditions built batch by batch
pick = np.linspace(0, len(ds) - 1, min(a.cases, len(ds))).astype(int)
g = torch.Generator().manual_seed(a.seed)
per = max(1, a.batch // a.ens)
out, t0 = [], time.time()
with torch.no_grad():
    for k in range(0, len(pick), per):
        cond = torch.stack([ds[i][0] for i in pick[k:k + per]]).repeat_interleave(a.ens, 0)
        out.append(diff.sample_fast(model, cond.to(device), shape, a.sample_steps, generator=g).cpu().numpy())
        done = min(k + per, len(pick))
        el = time.time() - t0
        print(f"sampled {done}/{len(pick)} cases, {el / 60:.1f} min, ~{el / done * (len(pick) - done) / 60:.1f} min left",
              flush=True)
ens = (norm.inverse("EMF", np.concatenate(out).reshape(len(pick), a.ens, *shape)) + emf_clim).astype(np.float32)
obs = emf_full[idx[pick]]
np.savez_compressed(f"{run_dir}/ensemble_{a.split}.npz", ens=ens, obs=obs, target_index=idx[pick],
                    day=days[idx[pick]], lat=lat, lev=fields.get("lev", np.array([])))

# ---- scores
clim = emf_full[split["train"]].mean(0)  # training-period time mean at each (level, latitude)
w = np.cos(np.deg2rad(lat))
w = w / w.mean()                               # mean 1 over latitude
crps = dc.crps_ensemble(ens, obs)              # (case, [lev,] lat)
mean = ens.mean(1)
var = ens.var(1, ddof=1)
m = a.ens


def wmean(x, weighted, axes):
    if weighted:
        return (x * w).mean(axes) / 1.0  # w has mean 1 along latitude
    return x.mean(axes)


def score(weighted, axes):
    r = np.sqrt(wmean((mean - obs) ** 2, weighted, axes))
    sp = np.sqrt(wmean(var, weighted, axes))
    cr = wmean(crps, weighted, axes)
    cl = np.sqrt(wmean((obs - clim) ** 2, weighted, axes))
    ca = wmean(np.abs(obs - clim), weighted, axes)
    d = {"rmse": r, "crps": cr, "spread": sp, "spread_skill": sp * np.sqrt((m + 1) / m) / r,
         "clim_rmse": cl, "clim_mae": ca, "rmse_ratio": r / cl, "crps_ratio": cr / ca}
    return {k: (np.round(v, 4).tolist() if np.ndim(v) else round(float(v), 4)) for k, v in d.items()}


all_axes = tuple(range(obs.ndim))
res = {"run": a.run, "ckpt": a.ckpt, "split": a.split, "n_cases": int(len(pick)), "n_ens": m,
       "sample_steps": a.sample_steps, "sampler": "DDIM eta=1, x0 clipped to +-12 std",
       "climatology": "training-period time mean at each (level, latitude)",
       "coslat": score(True, all_axes), "equal": score(False, all_axes)}
if levels:
    res["lev"] = fields["lev"].round(4).tolist()
    res["per_level_coslat"] = score(True, (0, 2))
    res["per_level_equal"] = score(False, (0, 2))
res["minutes"] = round((time.time() - t0) / 60, 1)
with open(f"{run_dir}/eval_{a.split}.json", "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps({k: res[k] for k in ("coslat", "equal")}, indent=1), flush=True)

# ---- figures
fig_dir = f"{ROOT}/Figures"
if levels:
    lev = fields["lev"]
    pl = res["per_level_coslat"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 4), dpi=130, sharey=True)
    axs[0].plot(pl["rmse"], lev, "o-", label="ensemble-mean RMSE")
    axs[0].plot(pl["spread"], lev, "s--", label="ensemble spread")
    axs[0].plot(pl["clim_rmse"], lev, "k-", lw=1, label="climatology RMSE")
    axs[0].set_xlabel(r"m$^2$ s$^{-2}$ (cos(lat) weighted)")
    axs[0].legend(fontsize=8)
    axs[1].plot(pl["rmse_ratio"], lev, "o-", label="RMSE / climatology RMSE")
    axs[1].plot(pl["crps_ratio"], lev, "s--", label="CRPS / climatology MAE")
    axs[1].set_xlabel("ratio (lower is better)")
    axs[1].legend(fontsize=8)
    axs[0].set_ylabel("sigma")
    axs[0].invert_yaxis()
    for ax in axs:
        ax.grid(alpha=0.3)
    fig.suptitle(f"{a.run} ({a.split}, {len(pick)} cases x {m} members)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/eval_levels_{a.split}_{a.run}.png")

    n_show = 4
    sel = np.linspace(0, len(pick) - 1, n_show).astype(int)
    fig, axes = plt.subplots(n_show, 4, figsize=(15, 2.6 * n_show), dpi=110, sharex=True, sharey=True)
    for r, c in enumerate(sel):
        vmax = np.abs(obs[c]).max()
        lv = np.linspace(-vmax, vmax, 21)
        for j, (fld, title) in enumerate(((obs[c], "truth"), (mean[c], "ensemble mean"),
                                           (ens[c, 0], "one member"), (ens[c].std(0), "ensemble std"))):
            ax = axes[r, j]
            cf = ax.contourf(lat, lev, fld, levels=lv if j < 3 else 11,
                             cmap="RdBu_r" if j < 3 else "viridis", extend="both")
            ax.set_title(f"day {days[idx[pick[c]]]:.1f}: {title}", fontsize=9)
            fig.colorbar(cf, ax=ax)
        axes[r, 0].set_ylabel("sigma")
    axes[0, 0].invert_yaxis()
    for ax in axes[-1]:
        ax.set_xlabel("latitude")
    fig.suptitle(r"$\overline{u'v'}$ (m$^2$ s$^{-2}$) on sigma levels, " + a.split)
    fig.tight_layout()
    fig.savefig(f"{fig_dir}/samples_{a.split}_{a.run}.png")
print("done", flush=True)
