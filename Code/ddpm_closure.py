"""Conditional DDPM for eddy closure.

Condition: [u\\bar] and [T\\bar] at the `n_hist` 6-hourly steps t-n_hist+1 ... t, shape (2*n_hist, lat).
           Default n_hist = 41: t-40 ... t, i.e. the current time and the 10 days (40 steps) before it.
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
    """Return dict with u, T, EMF of shape (time, lat) or (time, lev, lat), plus lat, time and lev (if any)."""
    with xr.open_dataset(path, decode_times=False, decode_timedelta=False) as ds:
        ds = ds.isel(time=slice(spinup_steps, None))
        out = {k: ds[k].values.astype(np.float32) for k in ("u", "T", "EMF")}
        out["lat"] = ds["lat"].values
        out["time"] = ds["time"].values
        if "lev" in ds.dims:
            out["lev"] = ds["lev"].values
    return out


def emf_climatology(emf, train_idx):
    """Training-period time mean of [u'v'] at each ([level,] latitude), antisymmetrized about the equator
    ((c - mirror(c)) / 2): [u'v'] changes sign under the hemispheric flip, so with this climatology the flip of
    an anomaly is exactly the anomaly of the flipped field. The symmetric part removed is tiny for PR0."""
    c = emf[train_idx].mean(0, dtype=np.float64)
    return (0.5 * (c - c[..., ::-1])).astype(np.float32)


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

    def __init__(self, per_lat=False, per_lev=False):
        self.per_lat = per_lat
        self.per_lev = per_lev  # fields (time, lev, lat): one mean/std per level, over time and latitude
        self.stats = {}

    def fit(self, fields, train_idx, n_hist):
        # every time step that any training sample touches (inputs and target)
        t_used = np.arange(train_idx[0] - n_hist + 1, train_idx[-1] + 1)
        for k in ("u", "T", "EMF"):
            x = fields[k][t_used]
            if self.per_lev:
                assert x.ndim == 3, "per_lev needs (time, lev, lat) fields"
                m, s = x.mean((0, 2), dtype=np.float64)[:, None], x.std((0, 2), dtype=np.float64)[:, None]
            elif self.per_lat:
                m, s = x.mean(0), x.std(0)
            else:
                m, s = np.float32(x.mean(dtype=np.float64)), np.float32(x.std(dtype=np.float64))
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
    """Samples (condition, target).

    hemi_flip=True (training only) mirrors a random half of the samples about the equator.
    In a dycore without topography and with symmetric forcing, the statistics are symmetric:
    [u] and [T] are even in latitude, [u'v'] is odd. So the mirrored sample is
    u(-lat), T(-lat) and -EMF(-lat). Needs scalar (not per-latitude) normalization; then
    in normalized units the flipped target is -y[::-1] - 2*m/s, given as emf_flip_offset.
    """

    def __init__(self, fields_norm, idx, n_hist, hemi_flip=False, emf_flip_offset=0.0):
        self.u = torch.from_numpy(fields_norm["u"])
        self.T = torch.from_numpy(fields_norm["T"])
        self.y = torch.from_numpy(fields_norm["EMF"])
        self.idx = idx
        self.n_hist = n_hist
        self.hemi_flip = hemi_flip
        # scalar, or (lev, 1) with per-level normalization (it is constant in latitude either way)
        self.emf_flip_offset = torch.as_tensor(np.asarray(emf_flip_offset), dtype=self.y.dtype)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = int(self.idx[i])
        s = t - self.n_hist + 1
        cond = torch.cat([self.u[s:t + 1], self.T[s:t + 1]], 0)  # (2*n_hist, [lev,] lat), oldest first
        y = self.y[t][None]                                      # (1, lat) or (1, lev, lat)
        if self.hemi_flip and torch.rand(()) < 0.5:
            cond = cond.flip(-1)
            y = -y.flip(-1) + self.emf_flip_offset
        return cond, y


def check_window(split, n_hist, n_lat, emf_flip_offset=0.0, hemi_flip=False, n_probe=2000, seed=0, n_lev=None):
    """Check the input window and the split with probe fields whose values encode (time, lev, lat).

    probe[t, k, j] = t + j/1000 + k/1e6 (no k term for 1-D fields), so every value tells which time,
    level and latitude it came from. For each split, the inputs of target t must be exactly the
    times t-n_hist+1 ... t in order (oldest first), with levels and latitudes in order (latitudes
    all mirrored when hemi_flip is on, with the target mirrored and sign-flipped). Blocks must not
    overlap: no valid/test input time may be <= the last training target, same for test vs valid.
    Raises AssertionError on any mismatch; returns a short report.
    """
    T = int(max(v[-1] for v in split.values())) + 1
    shape = (n_lat,) if n_lev is None else (n_lev, n_lat)
    t_ax = np.arange(T, dtype=np.float64).reshape(-1, *[1] * len(shape))
    j_ax = (np.arange(n_lat) / 1e3).reshape(*[1] * len(shape), n_lat)
    k_ax = 0.0 if n_lev is None else (np.arange(n_lev) / 1e6).reshape(1, n_lev, 1)
    probe = t_ax + j_ax + k_ax
    off = np.broadcast_to(np.asarray(emf_flip_offset, dtype=np.float64), shape)
    rng = np.random.default_rng(seed)
    rep, n_flipped = {}, 0
    for name, idx in split.items():
        flip = hemi_flip and name == "train"
        ds = ClosureDataset({"u": probe, "T": probe, "EMF": probe}, idx, n_hist,
                            hemi_flip=flip, emf_flip_offset=np.asarray(emf_flip_offset, dtype=np.float64))
        for i in rng.choice(len(idx), min(n_probe, len(idx)), replace=False):
            t = int(idx[i])
            cond, y = ds[i]
            cond, y = cond.numpy(), y.numpy()[0]
            want_t = np.arange(t - n_hist + 1, t + 1, dtype=np.float64)
            exp_in = probe[t - n_hist + 1:t + 1]  # times t-n_hist+1 ... t, levels and latitudes in order
            parts = (cond[:n_hist], cond[n_hist:])
            for part in parts:  # fractional parts encode lev/lat and are < 0.07, so floor gives the time
                got_t = np.floor(part.reshape(n_hist, -1).min(1) + 1e-9)
                assert np.array_equal(got_t, want_t), f"{name} t={t}: input times {got_t[[0, -1]]} != {want_t[[0, -1]]}"
            same = all(np.allclose(q, exp_in, rtol=0, atol=1e-8) for q in parts)
            mirrored = all(np.allclose(q, exp_in[..., ::-1], rtol=0, atol=1e-8) for q in parts)
            assert same or mirrored, f"{name} t={t}: input times/levels/latitudes wrong"
            assert flip or not mirrored, f"{name} t={t}: mirrored but flip is off"
            if mirrored:
                n_flipped += 1
                assert np.allclose(y, -probe[t][..., ::-1] + off, rtol=0, atol=1e-8), f"{name} t={t}: flipped target wrong"
            else:
                assert np.allclose(y, probe[t], rtol=0, atol=1e-8), f"{name} t={t}: target wrong"
        rep[name] = (int(idx[0]), int(idx[-1]))
    tr, va, te = split["train"], split["valid"], split["test"]
    if len(va):
        assert va[0] - n_hist + 1 > tr[-1], "valid inputs overlap training targets"
    if len(te):
        assert te[0] - n_hist + 1 > (va[-1] if len(va) else tr[-1]), "test inputs overlap earlier block"
    return {"targets": rep, "window": f"t-{n_hist - 1} ... t ({n_hist} steps)", "field_shape": shape,
            "flipped_in_probe": n_flipped}


# ----------------------------------------------------------------------------- model
def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], -1)


def _conv(dim):
    return {1: nn.Conv1d, 2: nn.Conv2d}[dim]


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim, dim=1):
        super().__init__()
        Conv = _conv(dim)
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = Conv(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = Conv(cout, cout, 3, padding=1)
        self.skip = Conv(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb).reshape(*temb.shape[:1], -1, *[1] * (h.dim() - 2))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet1D(nn.Module):
    """Denoiser eps(x_t, t, cond) on a latitude grid (dim=1) or a (lev, lat) grid (dim=2).

    Each spatial size is halved len(mults)-1 times (avg pooling); sizes that do not divide evenly
    are matched back with nearest interpolation on the way up.
    """

    def __init__(self, cond_ch, base=64, mults=(1, 2, 2), tdim=128, dim=1):
        super().__init__()
        self.dim = dim
        Conv = _conv(dim)
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim * 2), nn.SiLU(), nn.Linear(tdim * 2, tdim))
        self.inp = Conv(1 + cond_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.down, self.up = nn.ModuleList(), nn.ModuleList()
        c = base
        skips = []
        for i, co in enumerate(chs):
            self.down.append(ResBlock(c, co, tdim, dim))
            skips.append(co)
            c = co
        self.mid = ResBlock(c, c, tdim, dim)
        for i, co in reversed(list(enumerate(chs))):
            self.up.append(ResBlock(c + skips[i], co, tdim, dim))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), Conv(c, 1, 3, padding=1))
        self.n_levels = len(chs)

    def forward(self, x, t, cond):
        temb = self.tmlp(timestep_embedding(t, self.tdim))
        h = self.inp(torch.cat([x, cond], 1))
        hs = []
        for i, blk in enumerate(self.down):
            h = blk(h, temb)
            hs.append(h)
            if i < self.n_levels - 1:
                h = (F.avg_pool1d if self.dim == 1 else F.avg_pool2d)(h, 2)
        h = self.mid(h, temb)
        for j, blk in enumerate(self.up):
            i = self.n_levels - 1 - j
            if h.shape[2:] != hs[i].shape[2:]:
                h = F.interpolate(h, size=hs[i].shape[2:], mode="nearest")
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
        ab = self.abar.to(x0.device)[t].reshape(-1, *[1] * (x0.dim() - 1))
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def loss(self, model, x0, cond, generator=None):
        b = x0.shape[0]
        if generator is None:
            t = torch.randint(0, self.n_steps, (b,), device=x0.device)
            noise = torch.randn(x0.shape, device=x0.device)
        else:  # fixed-seed evaluation: draw on the CPU generator, then move (same numbers on CPU or GPU)
            t = torch.randint(0, self.n_steps, (b,), generator=generator).to(x0.device)
            noise = torch.randn(x0.shape, generator=generator).to(x0.device)
        return F.mse_loss(model(self.q_sample(x0, t, noise), t, cond), noise)

    @torch.no_grad()
    def sample(self, model, cond, n_lat, clip_x0=12.0):
        """n_lat: an int (1-D target, shape (1, n_lat)) or a tuple such as (n_lev, n_lat)."""
        """Ancestral sampling: one sample of [u'v'\\bar] (normalized) per condition."""
        x = torch.randn(cond.shape[0], 1, *np.atleast_1d(n_lat).tolist(), device=cond.device)
        betas, alphas, abar = self.betas, self.alphas, self.abar
        for i in reversed(range(self.n_steps)):
            t = torch.full((cond.shape[0],), i, device=cond.device, dtype=torch.long)
            eps = model(x, t, cond)
            if clip_x0:
                # same posterior mean, written through a clamped x0 (see sample_fast for why)
                x0 = ((x - (1 - abar[i]).sqrt() * eps) / abar[i].sqrt()).clamp(-clip_x0, clip_x0)
                ab_prev = abar[i - 1] if i > 0 else torch.tensor(1.0)
                mean = (ab_prev.sqrt() * betas[i] * x0 + alphas[i].sqrt() * (1 - ab_prev) * x) / (1 - abar[i])
            else:
                mean = (x - betas[i] / (1 - abar[i]).sqrt() * eps) / alphas[i].sqrt()
            if i > 0:
                var = betas[i] * (1 - abar[i - 1]) / (1 - abar[i])
                x = mean + var.sqrt() * torch.randn_like(x)
            else:
                x = mean
        return x

    @torch.no_grad()
    def sample_fast(self, model, cond, n_lat, n_steps=100, eta=1.0, generator=None, clip_x0=12.0, callback=None):
        """DDIM sampler (Song et al. 2021) on an evenly strided subset of the diffusion steps.

        eta=1 is stochastic like DDPM, eta=0 deterministic. With n_steps=n_steps_total and eta=1
        this matches ancestral sampling; 100 steps is ~10x faster and close in quality.
        clip_x0: clamp the predicted clean sample (normalized units). Near t=T, abar ~ 1e-9, so
        x0 = (x - sqrt(1-abar) eps)/sqrt(abar) amplifies tiny eps errors by ~1e4; without the clamp
        a few members blow up. 12 std is well beyond the training range of [u'v'] (about -7 ... 9).
        """
        ts = torch.linspace(self.n_steps - 1, 0, n_steps).round().long()
        abar = self.abar
        dev = cond.device
        x = torch.randn((cond.shape[0], 1, *np.atleast_1d(n_lat).tolist()), generator=generator).to(dev)
        for j, i in enumerate(ts):
            t = torch.full((cond.shape[0],), int(i), dtype=torch.long, device=dev)
            eps = model(x, t, cond)
            a_t = abar[i]
            a_p = abar[ts[j + 1]] if j + 1 < len(ts) else torch.tensor(1.0)
            x0 = (x - (1 - a_t).sqrt() * eps) / a_t.sqrt()
            if clip_x0:
                x0 = x0.clamp(-clip_x0, clip_x0)
                eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            if callback is not None:  # e.g. to record the denoising trajectory: (step, diffusion t, x_t, predicted x0)
                callback(j, int(i), x, x0)
            if j + 1 == len(ts):
                x = x0
                break
            sig = eta * ((1 - a_p) / (1 - a_t) * (1 - a_t / a_p)).sqrt()
            x = a_p.sqrt() * x0 + (1 - a_p - sig ** 2).clamp(min=0).sqrt() * eps
            x = x + sig * torch.randn(x.shape, generator=generator).to(dev)
        return x


class EMA:
    """Exponential moving average of the weights; the EMA copy is used for evaluation and sampling."""

    def __init__(self, model, decay=0.999):
        import copy
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        # warm-up: early on the average would be dominated by the random initial weights
        self.n = getattr(self, "n", 0) + 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.mul_(d).add_(p.detach(), alpha=1 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


# ----------------------------------------------------------------------------- sample-based skill
def crps_ensemble(ens, obs, chunk=50):
    """Fair ensemble CRPS. ens (n_case, n_ens, ...), obs (n_case, ...) -> (n_case, ...).

    Done in chunks of cases: the pairwise term needs n_ens^2 values per grid point.
    """
    if len(ens) > chunk:
        return np.concatenate([crps_ensemble(ens[k:k + chunk], obs[k:k + chunk], chunk)
                               for k in range(0, len(ens), chunk)])
    m = ens.shape[1]
    term1 = np.abs(ens - obs[:, None]).mean(1)
    term2 = np.abs(ens[:, :, None] - ens[:, None]).sum((1, 2)) / (2 * m * (m - 1))
    return term1 - term2


@torch.no_grad()
def sample_skill(model, diff, dataset, norm, truth_phys, n_cases=400, n_ens=16, n_steps=100,
                 batch=None, seed=0):
    """Draw an ensemble at n_cases evenly spaced times and score it in physical units (m^2 s^-2).

    Returns rmse of the ensemble mean, mean CRPS, spread/skill ratio, and the climatological
    RMSE (std of the truth about the training-period mean) for reference; for (lev, lat) targets
    also the RMSE and climatological RMSE of each level. Conditions are built batch by batch
    (not all n_cases*n_ens at once) to keep memory small.
    """
    model.eval()
    dev = next(model.parameters()).device
    g = torch.Generator().manual_seed(seed)
    pick = np.linspace(0, len(dataset) - 1, min(n_cases, len(dataset))).astype(int)
    shape = tuple(dataset[0][1].shape[1:])
    if batch is None:
        batch = 1024 if len(shape) == 1 else 256
    per = max(1, batch // n_ens)  # cases per batch
    out = []
    for k in range(0, len(pick), per):
        cond = torch.stack([dataset[i][0] for i in pick[k:k + per]]).repeat_interleave(n_ens, 0)
        out.append(diff.sample_fast(model, cond.to(dev), shape, n_steps, generator=g).cpu())
    ens = norm.inverse("EMF", torch.cat(out).numpy().reshape(len(pick), n_ens, *shape))
    obs = truth_phys[pick]
    mean = ens.mean(1)
    rmse = float(np.sqrt(((mean - obs) ** 2).mean()))
    spread = float(np.sqrt(ens.var(1, ddof=1).mean()))
    clim_err = (obs - norm.stats["EMF"][0]) ** 2
    res = {"rmse": rmse, "crps": float(crps_ensemble(ens, obs).mean()),
           "spread": spread, "spread_skill": spread * np.sqrt((n_ens + 1) / n_ens) / rmse,
           "clim_rmse": float(np.sqrt(clim_err.mean())), "n_cases": int(len(pick)), "n_ens": n_ens}
    if len(shape) == 2:
        res["rmse_lev"] = np.sqrt(((mean - obs) ** 2).mean((0, 2))).round(4).tolist()
        res["clim_rmse_lev"] = np.sqrt(clim_err.mean((0, 2))).round(4).tolist()
        res["spread_lev"] = np.sqrt(ens.var(1, ddof=1).mean((0, 2))).round(4).tolist()
    return res


# ----------------------------------------------------------------------------- training
@torch.no_grad()
def eval_loss(model, diff, loader, seed=0):
    """Denoising loss with a fixed seed, so values are comparable across epochs."""
    model.eval()
    g = torch.Generator().manual_seed(seed)
    tot, n = 0.0, 0
    dev = next(model.parameters()).device
    for cond, y in loader:
        cond, y = cond.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        tot += diff.loss(model, y, cond, generator=g).item() * len(y)
        n += len(y)
    return tot / n


def plot_losses(hist, path, title=""):
    """Loss vs epoch; with a sample-skill history, a second panel shows ensemble-mean RMSE and CRPS."""
    ep = np.arange(1, len(hist["train"]) + 1)
    sk = hist.get("skill") or []
    ncol = 2 if sk else 1
    fig, axs = plt.subplots(1, ncol, figsize=(5 * ncol, 3.5), dpi=150, squeeze=False)
    ax = axs[0, 0]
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
    if sk:
        ax = axs[0, 1]
        e = [d["epoch"] for d in sk]
        for split, c in (("valid", "C1"), ("test", "C2")):
            ax.plot(e, [d[split]["rmse"] for d in sk], "o-", color=c, label=f"{split} ens-mean RMSE")
            ax.plot(e, [d[split]["crps"] for d in sk], "s--", color=c, label=f"{split} CRPS")
        ax.axhline(sk[-1]["test"]["clim_rmse"], color="gray", lw=0.8, label="test climatology RMSE")
        ax.set_xlabel("epoch")
        ax.set_ylabel(r"[u'v'] skill (m$^2$ s$^{-2}$)")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def cpu_state(model):
    """state_dict with CPU tensors, so checkpoints load the same on lorenz (CPU) and hinton (GPU)."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def train(model, diff, loaders, epochs, lr, run_dir, fig_dir, run_name, config,
          ema_decay=None, skill_every=0, skill_kw=None, patience=0, min_delta=1e-3):
    """Train and save a loss-vs-epoch figure every epoch.

    patience > 0: early stopping. Stop when the validation DDPM loss (of the EMA weights, if any)
    has not improved by more than a fraction min_delta of its best value for `patience` epochs.
    The learning-rate schedule still spans `epochs`; hist["stopped_epoch"] records where it stopped.

    ema_decay: keep an EMA copy of the weights, used for evaluation, sampling and saving.
    skill_every > 0: every that many epochs (and at the end), sample an ensemble on valid and
    test (see sample_skill; skill_kw gives norm and truth arrays) and pick best.pt by
    validation CRPS. Otherwise best.pt is chosen by validation DDPM loss.
    """
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(fig_dir, exist_ok=True)
    dev = next(model.parameters()).device  # CPU or GPU: batches are moved to the model's device
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    ema = EMA(model, ema_decay) if ema_decay else None
    hist = {"train": [], "valid": [], "test": [], "skill": []}
    best = float("inf")
    best_vl, since_best = float("inf"), 0
    hist["stopped_epoch"] = None
    fig_path = os.path.join(fig_dir, f"loss_{run_name}.png")
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for cond, y in loaders["train"]:
            cond, y = cond.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            loss = diff.loss(model, y, cond)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if ema:
                ema.update(model)
            tot += loss.item() * len(y)
            n += len(y)
        sched.step()
        net = ema.model if ema else model
        hist["train"].append(tot / n)
        hist["valid"].append(eval_loss(net, diff, loaders["valid"]))
        hist["test"].append(eval_loss(net, diff, loaders["test"]))
        msg = (f"epoch {ep:3d}  train {hist['train'][-1]:.4f}  valid {hist['valid'][-1]:.4f}  "
               f"test {hist['test'][-1]:.4f}")
        if skill_every and (ep % skill_every == 0 or ep == epochs):
            kw = dict(skill_kw)
            norm, truth = kw.pop("norm"), kw.pop("truth")
            rec = {"epoch": ep}
            for split in ("valid", "test"):
                rec[split] = sample_skill(net, diff, loaders[split].dataset, norm, truth[split], **kw)
            hist["skill"].append(rec)
            score = rec["valid"]["crps"]
            msg += (f"  | valid RMSE {rec['valid']['rmse']:.2f} CRPS {rec['valid']['crps']:.2f}"
                    f"  test RMSE {rec['test']['rmse']:.2f} CRPS {rec['test']['crps']:.2f}"
                    f"  spread/skill {rec['test']['spread_skill']:.2f}")
            if score < best:
                best = score
                torch.save(cpu_state(net), os.path.join(run_dir, "best.pt"))
        elif not skill_every and hist["valid"][-1] < best:
            best = hist["valid"][-1]
            torch.save(cpu_state(net), os.path.join(run_dir, "best.pt"))
        stop = False
        if patience:
            if hist["valid"][-1] < best_vl * (1 - min_delta):
                best_vl, since_best = hist["valid"][-1], 0
            else:
                since_best += 1
            msg += f"  [no valid improvement for {since_best}/{patience}]" if since_best else ""
            if since_best >= patience:
                stop = True
                hist["stopped_epoch"] = ep
                msg += f"\nearly stop at epoch {ep}: best valid loss {best_vl:.4f}"
        print(msg + f"  ({time.time() - t0:.0f}s)", flush=True)
        with open(os.path.join(run_dir, "history.json"), "w") as f:
            json.dump({"config": config, "history": hist}, f, indent=1)
        plt.close(plot_losses(hist, fig_path, run_name))  # refreshed every epoch
        if stop:
            break
    torch.save(cpu_state(net), os.path.join(run_dir, "last.pt"))
    return hist, fig_path
