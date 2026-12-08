"""Command-line training of the eddy-closure DDPM (same pipeline as eddy_closure_ddpm.ipynb).

Example:
    python train_ddpm.py --epochs 200 --ema 0.999 --skill-every 20 --hemi-flip --tag flip

Writes runs/<run>/ (best.pt, last.pt, history.json, normalization.json, metrics.json),
Figures/loss_<run>.png (loss and sample-skill vs epoch) and Figures/samples_<run>.png.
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
p.add_argument("--exp", default="PR0")
p.add_argument("--levels", action="store_true",
               help="use the 20 sigma levels (data/<exp>_zonal_mean_sigma.nc, fields (time, lev, lat), 2-D U-Net) "
                    "instead of the barotropic mean")
p.add_argument("--norm", choices=("global", "per_lev"), default=None,
               help="z-score: one mean/std per variable (global) or per level; default per_lev with --levels")
p.add_argument("--n-hist", type=int, default=41, help="input steps t-n_hist+1 ... t; 41 = t-40 ... t")
p.add_argument("--split-hist", type=int, default=41,
               help="window length used only to place the train/valid/test blocks; 41 keeps the same test times "
                    "for every input window (must be >= --n-hist)")
p.add_argument("--spinup-steps", type=int, default=20000)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--base-channels", type=int, default=64)
p.add_argument("--diffusion-steps", type=int, default=1000)
p.add_argument("--ema", type=float, default=0.999, help="EMA decay; 0 = off")
p.add_argument("--hemi-flip", action="store_true", help="mirror half the training samples about the equator")
p.add_argument("--target", choices=("full", "anomaly"), default="full",
               help="full: generate [u'v']; anomaly: generate [u'v'] minus its training-period time mean at each "
                    "(level, latitude), antisymmetrized about the equator (saved as emf_climatology.npy); inputs unchanged")
p.add_argument("--skill-every", type=int, default=20, help="sample-based skill every N epochs; 0 = off")
p.add_argument("--skill-cases", type=int, default=400)
p.add_argument("--skill-ens", type=int, default=16)
p.add_argument("--sample-steps", type=int, default=100)
p.add_argument("--patience", type=int, default=0,
               help="early stopping: stop after this many epochs without validation-loss improvement; 0 = off")
p.add_argument("--min-delta", type=float, default=1e-3, help="relative improvement that counts for early stopping")
p.add_argument("--final-cases", type=int, default=1000,
               help="cases for the final scoring of best.pt; 0 = skip (use eval_ddpm.py instead)")
p.add_argument("--final-ens", type=int, default=32, help="members for the final scoring of best.pt")
p.add_argument("--device", default="auto", help="auto (cuda if available), cpu or cuda")
p.add_argument("--gpu-mem-gb", type=float, default=24, help="cap on this process's GPU memory (shared GPU)")
p.add_argument("--threads", type=int, default=30)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default="")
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
torch.manual_seed(a.seed)
np.random.seed(a.seed)

if a.norm is None:
    a.norm = "per_lev" if a.levels else "global"
assert a.levels or a.norm == "global", "per_lev normalization needs --levels"
config = dict(vars(a), split_frac=(0.7, 0.15, 0.15), n_folds=1, fold=None, per_lat_norm=False)
run_name = f"{a.exp}_ddpm{'3d' if a.levels else ''}_h{a.n_hist}" + (f"_{a.tag}" if a.tag else "") + "_" + time.strftime("%Y%m%d_%H%M%S")
run_dir, fig_dir = f"{ROOT}/runs/{run_name}", f"{ROOT}/Figures"
os.makedirs(run_dir, exist_ok=True)
print("run", run_name, flush=True)

data_file = f"{a.exp}_zonal_mean_sigma.nc" if a.levels else f"{a.exp}_barotropic_zonal_mean.nc"
fields = dc.load_fields(f"{ROOT}/data/{data_file}", spinup_steps=a.spinup_steps)
lat, days = fields["lat"], fields["time"]
n_time, n_lat = fields["u"].shape[0], fields["u"].shape[-1]
n_lev = fields["u"].shape[1] if a.levels else None
print("data", data_file, {k: fields[k].shape for k in ("u", "T", "EMF")}, flush=True)
assert a.split_hist >= a.n_hist, "--split-hist must be >= --n-hist"
split = dc.walk_forward_split(n_time, a.split_hist, config["split_frac"])
for k, idx in split.items():
    print(f"{k:5s}: {len(idx):6d} samples, target days {days[idx[0]]:8.1f} - {days[idx[-1]]:8.1f}", flush=True)

if a.target == "anomaly":
    # climatology from training targets only. Its antisymmetric part about the equator is used, so that the
    # hemispheric flip ([u'v'] -> -[u'v'] mirrored) maps an anomaly exactly onto the flipped anomaly.
    assert not a.final_cases and not a.skill_every, "use eval_ddpm.py to score anomaly runs (adds the climatology back)"
    emf_clim = dc.emf_climatology(fields["EMF"], split["train"])
    np.save(f"{run_dir}/emf_climatology.npy", emf_clim)
    fields["EMF"] = fields["EMF"] - emf_clim
    print("target: [u'v'] anomaly (minus the training-period mean at each (level, latitude))", flush=True)
norm = dc.Normalizer(per_lev=(a.norm == "per_lev")).fit(fields, split["train"], a.n_hist)
fields_n = {k: norm.transform(k, fields[k]).astype(np.float32) for k in ("u", "T", "EMF")}
with open(f"{run_dir}/normalization.json", "w") as f:
    json.dump(norm.to_json(), f)
m, s = norm.stats["EMF"]
flip_offset = (-2 * m / s).astype(np.float32)  # scalar, or (lev, 1) per level

loaders = {
    k: torch.utils.data.DataLoader(
        dc.ClosureDataset(fields_n, idx, a.n_hist, hemi_flip=(a.hemi_flip and k == "train"),
                          emf_flip_offset=flip_offset),
        batch_size=a.batch_size, shuffle=(k == "train"), drop_last=(k == "train"),
        num_workers=(4 if device.type == "cuda" else 0), pin_memory=(device.type == "cuda"),
        persistent_workers=(device.type == "cuda"))
    for k, idx in split.items()
}

# ---- window check: probe fields that encode (time, lat), then the real normalized data
chk = dc.check_window(split, a.n_hist, n_lat, emf_flip_offset=flip_offset, hemi_flip=a.hemi_flip, n_lev=n_lev)
print("window check (probe) OK:", chk, flush=True)
for k in ("train", "valid", "test"):
    ds_k = dc.ClosureDataset(fields_n, split[k], a.n_hist)  # no flip: compare with the raw arrays
    for i in (0, len(ds_k) // 2, len(ds_k) - 1):
        t = int(split[k][i])
        c, y = ds_k[i]
        assert np.array_equal(c[:a.n_hist].numpy(), fields_n["u"][t - a.n_hist + 1:t + 1])
        assert np.array_equal(c[a.n_hist:].numpy(), fields_n["T"][t - a.n_hist + 1:t + 1])
        assert np.array_equal(y[0].numpy(), fields_n["EMF"][t])
    t = int(split[k][0])
    print(f"window check (data) OK: {k} first target day {days[t]:.2f}, inputs days "
          f"{days[t - a.n_hist + 1]:.2f} ... {days[t]:.2f} ({a.n_hist} steps)", flush=True)
config["window_check"] = chk

model = dc.UNet1D(cond_ch=2 * a.n_hist, base=a.base_channels, dim=2 if a.levels else 1).to(device)
diff = dc.Diffusion(a.diffusion_steps)
print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.2f} M parameters", flush=True)

truth = {k: fields["EMF"][split[k]] for k in ("valid", "test")}
skill_kw = dict(norm=norm, truth=truth, n_cases=a.skill_cases, n_ens=a.skill_ens, n_steps=a.sample_steps)
hist, fig_path = dc.train(model, diff, loaders, a.epochs, a.lr, run_dir, fig_dir, run_name, config,
                          ema_decay=a.ema or None, skill_every=a.skill_every, skill_kw=skill_kw,
                          patience=a.patience, min_delta=a.min_delta)
if not a.final_cases:
    print("training done; final scoring skipped (run eval_ddpm.py)", flush=True)
    raise SystemExit

# final scoring of best.pt with a larger ensemble, plus example profiles
model.load_state_dict(torch.load(f"{run_dir}/best.pt", map_location=device))
model.eval()
final = {k: dc.sample_skill(model, diff, loaders[k].dataset, norm, truth[k], n_cases=a.final_cases,
                            n_ens=a.final_ens, n_steps=a.sample_steps, seed=1) for k in ("valid", "test")}
best_ep = min(hist["skill"], key=lambda d: d["valid"]["crps"])["epoch"] if hist["skill"] else None
with open(f"{run_dir}/metrics.json", "w") as f:
    json.dump({"best_epoch": best_ep, "final_loss": {k: hist[k][-1] for k in ("train", "valid", "test")},
               "best_pt_skill": final}, f, indent=1)
print("best epoch", best_ep, json.dumps(final, indent=1), flush=True)

n_cases, n_ens = 4, 8
ds = loaders["test"].dataset
pick = np.linspace(0, len(ds) - 1, n_cases).astype(int)
cond = torch.stack([ds[i][0] for i in pick]).repeat_interleave(n_ens, 0)
shape = tuple(ds[0][1].shape[1:])
samp = norm.inverse("EMF", diff.sample_fast(model, cond.to(device), shape, a.sample_steps).cpu().numpy().reshape(n_cases, n_ens, *shape))
if not a.levels:
    fig, axes = plt.subplots(1, n_cases, figsize=(4 * n_cases, 3.2), dpi=120, sharey=True)
    for ax, c in zip(axes, range(n_cases)):
        ax.plot(lat, samp[c].T, color="C0", alpha=0.3, lw=0.8)
        ax.plot(lat, samp[c].mean(0), color="C0", lw=2, label="DDPM ensemble mean")
        ax.plot(lat, truth["test"][pick[c]], color="k", lw=2, label="truth")
        ax.set_title(f"day {days[split['test'][pick[c]]]:.1f}")
        ax.set_xlabel("latitude")
    axes[0].set_ylabel(r"$[\overline{u'v'}]$ (m$^2$ s$^{-2}$)")
    axes[0].legend(fontsize=8)
else:
    # rows: test cases; columns: truth, ensemble mean, one member, ensemble std (sigma on the y axis, top up)
    lev = fields["lev"]
    fig, axes = plt.subplots(n_cases, 4, figsize=(15, 2.6 * n_cases), dpi=110, sharex=True, sharey=True)
    for c in range(n_cases):
        tr = truth["test"][pick[c]]
        vmax = np.abs(tr).max()
        lv = np.linspace(-vmax, vmax, 21)
        for j, (fld, title) in enumerate(((tr, "truth"), (samp[c].mean(0), "ensemble mean"),
                                           (samp[c, 0], "one member"), (samp[c].std(0), "ensemble std"))):
            ax = axes[c, j]
            cf = ax.contourf(lat, lev, fld, levels=lv if j < 3 else 11, cmap="RdBu_r" if j < 3 else "viridis", extend="both")
            ax.set_title(f"day {days[split['test'][pick[c]]]:.1f}: {title}", fontsize=9)
            fig.colorbar(cf, ax=ax)
        axes[c, 0].set_ylabel("sigma")
    axes[0, 0].invert_yaxis()
    for ax in axes[-1]:
        ax.set_xlabel("latitude")
    fig.suptitle(r"$\overline{u'v'}$ (m$^2$ s$^{-2}$) on sigma levels, test period")
fig.tight_layout()
fig.savefig(f"{fig_dir}/samples_{run_name}.png")
print("done", flush=True)
