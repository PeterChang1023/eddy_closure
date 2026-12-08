"""Conditional DDPM for eddy closure.

Condition: [u\\bar] and [T\\bar] over the past `n_hist` 6-hourly steps (t-n_hist+1 ... t), shape (2*n_hist, lat).
Target:    [u'v'\\bar] at time t, shape (1, lat).

Pieces: data loading, walk-forward split, z-score normalization (training statistics only),
a 1-D U-Net denoiser over latitude, the DDPM forward/reverse process, a training loop, and the loss plot.
"""
import json
import math
import os
import time

import xarray as xr
import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# ----------------------------------------------------------------------------- data
def load_fields(path, spinup_steps=0):
    """Return dict with u, T, EMF of shape (time, lat), plus lat (deg) and time (model day)."""
    with xr.open_dataset(path, decode_times=False, decode_timedelta=False) as ds:
        ds = ds.isel(time=slice(spinup_steps, None))
        out = {k: ds[k].values.astype(np.float32) for k in ("u", "T", "EMF")}
        out["lat"] = ds["lat"].values
        out["time"] = ds["time"].values
    return out


def walk_forward_split(n_time, n_hist, frac=(0.7, 0.15, 0.15), n_folds=1, fold=None):
    """Chronological train/valid/test blocks of *target* time indices, with no overlap.

    A sample with target time t uses inputs t-n_hist+1 ... t. Each later block starts
    `n_hist` steps after the previous one ends, so no input window reaches back into
    an earlier block: valid/test inputs never contain training targets and vice versa.

    With n_folds > 1 this is an expanding-window walk-forward: the last (valid+test) part of
    the record is split into n_folds consecutive pieces; fold k trains on everything before
    piece k. `fold=None` returns the last fold (the largest training set).
    """
    first = n_hist - 1  # first target index with a full input window
    usable = n_time - first
    if n_folds == 1:
        n_tr = int(usable * frac[0])
        n_va = int(usable * frac[1])
        a = first + n_tr
        b = a + n_hist + n_va
        return {
            "train": np.arange(first, a),
            "valid": np.arange(a + n_hist, b),
            "test": np.arange(b + n_hist, n_time),
        }
    # expanding window folds
    hold = int(usable * (frac[1] + frac[2]))
    start_hold = n_time - hold
    piece = hold // n_folds
    k = n_folds - 1 if fold is None else fold
    tr_end = start_hold + k * piece
    va_len = int(piece * frac[1] / (frac[1] + frac[2]))
    va = np.arange(tr_end + n_hist, tr_end + va_len)
    te = np.arange(tr_end + va_len + n_hist, tr_end + piece)
    return {"train": np.arange(first, tr_end), "valid": va, "test": te}


class Normalizer:
    """z-score (mean 0, std 1) per variable, statistics from the training period only.

    No min-max scaling to [-1, 1]: atmospheric fields have no fixed upper bound.
    per_lat=True uses a separate mean/std at each latitude instead of one scalar per variable.
    """

    def __init__(self, per_lat=False):
        self.per_lat = per_lat
        self.stats = {}

    def fit(self, fields, train_idx, n_hist):
        # every time step that any training sample touches (inputs and target)
        t_used = np.arange(train_idx[0] - n_hist + 1, train_idx[-1] + 1)
        for k in ("u", "T", "EMF"):
            x = fields[k][t_used]
            if self.per_lat:
                m, s = x.mean(0), x.std(0)
            else:
                m, s = np.float32(x.mean()), np.float32(x.std())
            self.stats[k] = (np.asarray(m, np.float32), np.asarray(s, np.float32))
        return self

    def transform(self, k, x):
        m, s = self.stats[k]
        return (x - m) / s

    def inverse(self, k, x):
        m, s = self.stats[k]
        return x * s + m

    def to_json(self):
        return {k: [np.asarray(m).tolist(), np.asarray(s).tolist()] for k, (m, s) in self.stats.items()}


class ClosureDataset(torch.utils.data.Dataset):
    def __init__(self, fields_norm, idx, n_hist):
        self.u = torch.from_numpy(fields_norm["u"])
        self.T = torch.from_numpy(fields_norm["T"])
        self.y = torch.from_numpy(fields_norm["EMF"])
        self.idx = idx
        self.n_hist = n_hist

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = int(self.idx[i])
        s = t - self.n_hist + 1
        cond = torch.cat([self.u[s:t + 1], self.T[s:t + 1]], 0)  # (2*n_hist, lat), oldest first
        return cond, self.y[t][None]                             # (1, lat)


# ----------------------------------------------------------------------------- model
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv1d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv1d(cout, cout, 3, padding=1)
        self.skip = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """Denoiser eps(x_t, t, cond) on a latitude grid (length must be divisible by 4)."""

    def __init__(self, cond_ch, base=64, mults=(1, 2, 2), tdim=128):
        super().__init__()
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim * 2), nn.SiLU(), nn.Linear(tdim * 2, tdim))
        self.inp = nn.Conv1d(1 + cond_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = base
        skips = []
        for i, co in enumerate(chs):
            self.down.append(ResBlock(c, co, tdim))
            skips.append(co)
            c = co
        self.mid = ResBlock(c, c, tdim)
        for i, co in reversed(list(enumerate(chs))):
            self.up.append(ResBlock(c + skips[i], co, tdim))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv1d(c, 1, 3, padding=1))
        self.n_levels = len(chs)

    def forward(self, x, t, cond):
        temb = self.tmlp(timestep_embedding(t, self.tdim))
        h = self.inp(torch.cat([x, cond], 1))
        hs = []
        for i, blk in enumerate(self.down):
            h = blk(h, temb)
            hs.append(h)
            if i < self.n_levels - 1:
                h = F.avg_pool1d(h, 2)
        h = self.mid(h, temb)
        for j, blk in enumerate(self.up):
            i = self.n_levels - 1 - j
            if h.shape[-1] != hs[i].shape[-1]:
                h = F.interpolate(h, size=hs[i].shape[-1], mode="nearest")
            h = blk(torch.cat([h, hs[i]], 1), temb)
        return self.out(h)


# ----------------------------------------------------------------------------- diffusion
class Diffusion:
    """Standard DDPM (Ho et al. 2020) with epsilon prediction and a cosine noise schedule."""

    def __init__(self, n_steps=1000):
        self.n_steps = n_steps
        s = 0.008
        x = torch.linspace(0, n_steps, n_steps + 1, dtype=torch.float64)
        ac = torch.cos(((x / n_steps) + s) / (1 + s) * math.pi / 2) ** 2
        ac = ac / ac[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
        self.betas = betas.float()
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)

    def q_sample(self, x0, t, noise):
        ab = self.abar.to(x0.device)[t][:, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, x0, cond, generator=None):
        b = x0.shape[0]
        t = torch.randint(0, self.n_steps, (b,), device=x0.device, generator=generator)
        noise = torch.randn(x0.shape, device=x0.device, generator=generator)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t, cond), noise)

    @torch.no_grad()
    def sample(self, model, cond, n_lat):
        """Ancestral sampling: one sample of [u'v'\\bar] (normalized) per condition."""
        x = torch.randn(cond.shape[0], 1, n_lat, device=cond.device)
        betas, alphas, abar = self.betas, self.alphas, self.abar
        for i in reversed(range(self.n_steps)):
            t = torch.full((cond.shape[0],), i, device=cond.device, dtype=torch.long)
            eps = model(x, t, cond)
            mean = (x - betas[i] / (1 - abar[i]).sqrt() * eps) / alphas[i].sqrt()
            if i > 0:
                var = betas[i] * (1 - abar[i - 1]) / (1 - abar[i])
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean
        return x


# ----------------------------------------------------------------------------- training
@torch.no_grad()
def eval_loss(model, diff, loader, seed=0):
    """Denoising loss with a fixed seed, so values are comparable across epochs."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot, n = 0.0, 0
    for cond, y in loader:
        tot += diff.loss(model, y, cond, generator=g).item() * len(y)
        n += len(y)
    return tot / n


def plot_losses(hist, path, title=""):
    ep = np.arange(1, len(hist["train"]) + 1)
    fig, ax = plt.subplots(figsize=(5, 3.5), dpi=150)
    ax.plot(ep, hist["train"], label="training")
    if hist.get("valid"):
        ax.plot(ep, hist["valid"], label="validation")
    ax.plot(ep, hist["test"], label="testing")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("DDPM loss (MSE of predicted noise)")
    ax.set_title(title, fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    return fig


def train(model, diff, loaders, epochs, lr, run_dir, fig_dir, run_name, config):
    """Train, keep the best model by validation loss, and save a loss-vs-epoch figure every run."""
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    hist = {"train": [], "valid": [], "test": []}
    best = float("inf")
    fig_path = os.path.join(fig_dir, f"loss_{run_name}.png")
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for cond, y in loaders["train"]:
            loss = diff.loss(model, y, cond)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        hist["train"].append(tot / n)
        hist["valid"].append(eval_loss(model, diff, loaders["valid"]))
        hist["test"].append(eval_loss(model, diff, loaders["test"]))
        if hist["valid"][-1] < best:
            best = hist["valid"][-1]
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        print(f"epoch {ep:3d}  train {hist['train'][-1]:.4f}  valid {hist['valid'][-1]:.4f}  "
              f"test {hist['test'][-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump({"config": config, "history": hist}, f, indent=1)
        plt.close(plot_losses(hist, fig_path, run_name))  # refreshed every epoch
    torch.save(model.state_dict(), os.path.join(run_dir, "last.pt"))
    return hist, fig_path
