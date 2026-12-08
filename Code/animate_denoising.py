"""Animation of the DDPM denoising process for one test time (GIF).

Panels (latitude x sigma, physical units m^2 s^-2, same colour scale):
  1. x_t of member 1: the sample being denoised, from pure noise to the final [u'v']
  2. the model's current estimate of the clean field for member 1 (predicted x0)
  3. ensemble mean of that estimate over all members
  4. truth
Uses the DDIM sampler (same as eval_ddpm.py), one frame per sampler step. The first frame (pure noise) and the\nfirst steps are shown slowly, later steps faster, and the final state is held for 4 s.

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

import ddpm_closure as dc

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")
p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--ckpt", default="best.pt")
p.add_argument("--case", type=float, default=0.5, help="position in the test period, 0 = first, 1 = last")
p.add_argument("--pick", choices=("case", "balanced"), default="balanced",
               help="balanced: the test time whose [u'v'] has the strongest positive AND negative structure "
                    "(largest min(max, -min)); case: use --case")
p.add_argument("--ens", type=int, default=8)
p.add_argument("--vmax", type=float, default=0, help="colour range +-vmax (m2/s2); 0 = 1.1 x the 99.5th percentile of |truth|")
p.add_argument("--sample-steps", type=int, default=100)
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
if a.pick == "balanced":
    e = fields["EMF"][test]
    i = int(np.argmax(np.minimum(e.max((1, 2)), -e.min((1, 2)))))
    print(f"balanced pick: max {e[i].max():.1f}, min {e[i].min():.1f} m2/s2")
else:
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
vmax = a.vmax or float(np.percentile(np.abs(truth), 99.5)) * 1.1
levels = np.linspace(-vmax, vmax, 25)
rmse_final = float(np.sqrt(((phys(final[:, 0].numpy()).mean(0) - truth) ** 2 *
                            np.cos(np.deg2rad(lat))).mean() / np.cos(np.deg2rad(lat)).mean()))

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14})
fig, axs = plt.subplots(2, 2, figsize=(12, 10), dpi=80, sharex=True, sharey=True)
axs = axs.ravel()
titles = ("x_t (member 1): being denoised", "predicted clean field (member 1)",
          f"ensemble mean of prediction ({a.ens} members)", "truth")


def draw(k):
    j, step, x, x0 = frames[min(k, len(frames) - 1)]
    fields_k = (phys(x[0]), phys(x0[0]), phys(x0).mean(0), truth)
    for n, (ax, f, ttl) in enumerate(zip(axs, fields_k, titles)):
        ax.clear()
        ax.contourf(lat, lev, np.clip(f, -vmax, vmax), levels=levels, cmap="RdBu_r", extend="both")
        ax.set_title(ttl)
        if n >= 2:
            ax.set_xlabel("latitude")
        if n % 2 == 0:
            ax.set_ylabel("sigma")
    axs[0].set_ylim(1, 0)
    done = k >= len(frames) - 1
    noise = 0.0 if done else float((1 - diff.abar[step]).sqrt())
    if done:
        status = f"done: ensemble-mean RMSE {rmse_final:.2f} m$^2$/s$^2$"
    elif j == 0:
        status = "start: pure Gaussian noise"
    else:
        status = f"step {j + 1}/{a.sample_steps}   noise std {noise:.2f}"
    fig.suptitle(f"DDPM denoising of [u'v'], test day {days[t]:.1f}\n"
                 f"input [u],[T] at t-{n_hist - 1} ... t      {status}", fontsize=16)


def duration(k):
    """ms per frame: slow at the start, where the field changes most, faster later, long hold at the end."""
    if k == 0:
        return 2500
    if k >= len(frames) - 1:
        return 4000
    if k < 10:
        return 600
    if k < 30:
        return 250
    return 90


from PIL import Image  # noqa: E402

sm = plt.cm.ScalarMappable(cmap="RdBu_r", norm=plt.Normalize(-vmax, vmax))
draw(0)
fig.colorbar(sm, ax=axs.tolist(), shrink=0.9, pad=0.02, extend="both", label="[u'v'] (m$^2$/s$^2$)")
images, durs = [], []
for k in range(len(frames)):
    draw(k)
    fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]).convert("P", palette=Image.ADAPTIVE))
    durs.append(duration(k))
out = f"{ROOT}/Figures/denoising_{a.run}_day{days[t]:.1f}.gif"
images[0].save(out, save_all=True, append_images=images[1:], duration=durs, loop=0, optimize=True)
print("wrote", out, f"({len(images)} frames, {sum(durs) / 1000:.1f} s)")
