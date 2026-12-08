"""One figure per input window, same layout and axes: DDPM vs LR, EOF-LR, LLR (all with that window).

Reads runs/<run>/eval_compare_test.json (compare_baselines.py) for each run given and writes
Figures/compare_<window>_test.png. Shared x-limits across the figures so they can be laid side by side.

Example:
    python plot_compare.py --runs <run_h41> <run_h1>
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.environ.get("EDDY_ROOT", "/data92/PeterChang/eddy_closure")
p = argparse.ArgumentParser()
p.add_argument("--runs", nargs="+", required=True)
a = p.parse_args()

METHODS = (("DDPM", "o-", "C0"), ("LR", "s-", "C1"), ("EOF-LR", "^-", "C2"), ("LLR", "v-", "C3"))
res = [json.load(open(f"{ROOT}/runs/{r}/eval_compare_test.json")) for r in a.runs]
xmax = [max(max(r[m]["per_level_coslat"][k]) for r in res for m, _, _ in METHODS) * 1.05
        for k in ("rmse_ratio", "crps_ratio")]

for r in res:
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6), dpi=140, sharey=True)
    for m, mk, col in METHODS:
        pl, c = r[m]["per_level_coslat"], r[m]["coslat"]
        axs[0].plot(pl["rmse_ratio"], r["lev"], mk, color=col, ms=4, label=f"{m}  {c['rmse']:.2f} ({c['rmse_ratio']:.2f})")
        axs[1].plot(pl["crps_ratio"], r["lev"], mk, color=col, ms=4, label=f"{m}  {c['crps']:.2f} ({c['crps_ratio']:.2f})")
    for ax, xm, xl, tl in zip(axs, xmax, ("RMSE / climatology RMSE", "CRPS / climatology MAE"),
                              ("RMSE, all levels (ratio)", "CRPS, all levels (ratio)")):
        ax.set_xlim(0, xm)
        ax.axvline(1, color="0.6", lw=0.8, ls="--")
        ax.set_xlabel(xl)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5, title=tl, title_fontsize=7.5)
    axs[0].set_ylabel("sigma")
    axs[0].invert_yaxis()
    s = r["settings"]
    fig.suptitle(f"Input for every method: [u], [T] at {r['window']}  ->  [u'v'](t).  Test, {r['n_cases']} cases, "
                 f"cos(lat) weighted, lower is better\nLR {s['LR_features']} features; EOF-LR K={s['EOF_K']}; "
                 f"DDPM run {r['run']}", fontsize=8)
    fig.tight_layout()
    out = f"{ROOT}/Figures/compare_h{r['n_hist']}_test.png"
    fig.savefig(out)
    print("wrote", out)
