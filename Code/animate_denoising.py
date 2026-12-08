"""Animation of the DDPM denoising process for one test time (GIF).

Panels (latitude x sigma, physical units m^2 s^-2, same colour scale):
  1. x_t of member 1: the sample being denoised, from pure noise to the final [u'v']
  2. the model's current estimate of the clean field for member 1 (predicted x0)
  3. ensemble mean of that estimate over all members
  4. truth
Uses the DDIM sampler (same as eval_ddpm.py), one frame per sampler step, plus a few frames held at the end.

Example (lorenz):
    taskset -c 0-3 python animate_denoising.py --run PR0_ddpm3d_h41_C_perlev_ema200_flip_20261208_002905 --threads 4
Writes Figures/denoising_<run>.gif
"""
import argparse
import json
import os

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

import ddpm_closure as dc

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ckpt", default="best.pt")
p.add_argument("--case", type=float, default=0.5, help="position in the test period, 0 = first, 1 = last")
p.add_argument("--ens", type=int, default=8)
p.add_argument("--sample-steps", type=int, default=100)
p.add_argument("--hold", type=int, default=20, help="extra frames showing the final state")
p.add_argument("--fps", type=int, default=12)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()
torch.set_num_threads(a.threads)

run_dir = f"{ROOT}/runs/{a.run}"
cfg = json.load(open(f"{run_dir}/history.json"))["config"]
assert cfg.get("levels"), "written for the multi-level runs"
n_hist = cfg["n_hist"]
fields = dc.load_fields(f"{ROOT}/data/{cfg['exp']}_zonal_mean_sigma.nc", spinup_steps=cfg["spinup_steps"])
lat, lev, days = fields["lat"], fields["lev"], fields["time"]
split = dc.walk_forward_split(fields["u"].shape[0], cfg.get("split_hist", n_hist), tuple(cfg["split_frac"]))
norm = dc.Normalizer(per_lev=(cfg.get("norm") == "per_lev")).fit(fields, split["train"], n_hist)
saved = json.load(open(f"{run_dir}/normalization.json"))
for k in ("u", "T", "EMF"):
    assert np.allclose(np.ravel(saved[k][0]), np.ravel(norm.stats[k][0]), rtol=1e-5, atol=1e-5), k
fields_n = {k: norm.transform(k, fields[k]).astype(np.float32) for k in ("u", "T", "EMF")}
test = split["test"]
i = int(round(a.case * (len(test) - 1)))
t = int(test[i])
ds = dc.ClosureDataset(fields_n, test, n_hist)
cond, y = ds[i]
assert np.array_equal(cond[:n_hist].numpy(), fields_n["u"][t - n_hist + 1:t + 1]), "window wrong"
assert np.array_equal(cond[n_hist:].numpy(), fields_n["T"][t - n_hist + 1:t + 1]), "window wrong"
print(f"test time day {days[t]:.2f}; inputs days {days[t - n_hist + 1]:.2f} ... {days[t]:.2f} ({n_hist} steps)")

model = dc.UNet1D(cond_ch=2 * n_hist, base=cfg["base_channels"], dim=2)
model.load_state_dict(torch.load(f"{run_dir}/{a.ckpt}", map_location="cpu"))
model.eval()
diff = dc.Diffusion(cfg["diffusion_steps"])
frames = []


def record(j, step, x, x0):
    frames.append((j, step, x[:, 0].numpy().copy(), x0[:, 0].numpy().copy()))


with torch.no_grad():
    g = torch.Generator().manual_seed(a.seed)
    final = diff.sample_fast(model, cond[None].repeat(a.ens, 1, 1, 1), tuple(y.shape[1:]), n_steps=a.sample_steps,
                             generator=g, callback=record)
frames.append((len(frames), 0, final[:, 0].numpy(), final[:, 0].numpy()))  # the returned sample


def phys(z):
    return norm.inverse("EMF", z)


truth = fields["EMF"][t]
vmax = float(np.percentile(np.abs(truth), 99.5)) * 1.1
levels = np.linspace(-vmax, vmax, 25)
rmse_final = float(np.sqrt(((phys(final[:, 0].numpy()).mean(0) - truth) ** 2 *
                            np.cos(np.deg2rad(lat))).mean() / np.cos(np.deg2rad(lat)).mean()))

fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), dpi=90, sharey=True)
titles = ("x_t (member 1): being denoised", "predicted clean field (member 1)",
          f"ensemble mean of prediction ({a.ens} members)", "truth")


def draw(k):
    j, step, x, x0 = frames[min(k, len(frames) - 1)]
    fields_k = (phys(x[0]), phys(x0[0]), phys(x0).mean(0), truth)
    for ax, f, ttl in zip(axs, fields_k, titles):
        ax.clear()
        ax.contourf(lat, lev, np.clip(f, -vmax, vmax), levels=levels, cmap="RdBu_r", extend="both")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("latitude")
    axs[0].set_ylabel("sigma")
    axs[0].set_ylim(1, 0)
    noise = float((1 - diff.abar[step]).sqrt()) if j < len(frames) - 1 else 0.0
    done = k >= len(frames) - 1
    fig.suptitle(f"DDPM denoising of [u'v'] at test day {days[t]:.1f}, input [u],[T] at t-{n_hist - 1} ... t   |   "
                 + (f"done: ensemble-mean RMSE {rmse_final:.2f} m$^2$/s$^2$" if done else
                    f"sampler step {j + 1}/{a.sample_steps}, diffusion t = {step}, noise std {noise:.2f}"),
                 fontsize=10)


draw(0)
sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-vmax, vmax))
fig.colorbar(sm, ax=axs, shrink=0.85, pad=0.01, label="[u'v'] (m$^2$/s$^2$)")
anim = FuncAnimation(fig, draw, frames=len(frames) + a.hold, interval=1000 / a.fps)
out = f"{ROOT}/Figures/denoising_{a.run}.gif"
anim.save(out, writer=PillowWriter(fps=a.fps))
print("wrote", out, f"({len(frames) + a.hold} frames)")
