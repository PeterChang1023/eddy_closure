"""One figure per input window, same layout and axes: DDPM vs LR, EOF-LR, LLR (all with that window).

Reads runs/<run>/eval_compare_test.json (compare_baselines.py) for each run given and writes
Figures/compare_h<n_hist>_<norm>_test.png. Shared x-limits across the figures given in one call.
The title says how the mean/std normalization was done.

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
NORM_TEXT = {
    "per_lev": "z-score PER LEVEL: mean/std of each sigma level over time and latitude (training period)",
    "global": "z-score WHOLE FIELD: one mean/std per variable over time, all levels and latitudes (training period)",
}
NORM_SHORT = {"per_lev": "per-level z-score", "global": "whole-field z-score"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args()

    methods = (("DDPM", "o-", "C0"), ("LR", "s-", "C1"), ("EOF-LR", "^-", "C2"), ("LLR", "v-", "C3"))
    res = [json.load(open(f"{ROOT}/runs/{r}/eval_compare_test.json")) for r in a.runs]
    xmax = [max(max(r[m]["per_level_coslat"][k]) for r in res for m, _, _ in methods) * 1.05
            for k in ("rmse_ratio", "crps_ratio")]
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13})
    for r in res:
        norm = r.get("norm", "per_lev")
        fig, axs = plt.subplots(1, 2, figsize=(12, 7.2), dpi=130, sharey=True)
        for m, mk, col in methods:
            pl, c = r[m]["per_level_coslat"], r[m]["coslat"]
            axs[0].plot(pl["rmse_ratio"], r["lev"], mk, color=col, ms=5,
                        label=f"{m}  {c['rmse']:.2f} ({c['rmse_ratio']:.2f})")
            axs[1].plot(pl["crps_ratio"], r["lev"], mk, color=col, ms=5,
                        label=f"{m}  {c['crps']:.2f} ({c['crps_ratio']:.2f})")
        for ax, xm, xl, tl in zip(axs, xmax, ("RMSE / climatology RMSE", "CRPS / climatology MAE"),
                                  ("RMSE, all levels (ratio)", "CRPS, all levels (ratio)")):
            ax.set_xlim(0, xm)
            ax.axvline(1, color="0.6", lw=0.8, ls="--")
            ax.set_xlabel(xl)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=10, title=tl, title_fontsize=10)
        axs[0].set_ylabel("sigma")
        axs[0].invert_yaxis()
        s = r["settings"]
        fig.suptitle(f"Input: [u], [T] at {r['window']}  ->  [u'v'](t)    |    {NORM_SHORT[norm]}",
                     fontsize=18, fontweight="bold", y=0.985)
        fig.text(0.5, 0.905, f"{NORM_TEXT[norm]}\nbaselines use the same input z-score and predict [u'v'] minus "
                 f"climatology (not z-scored)\ntest, {r['n_cases']} cases, cos(lat) weighted, lower is better; "
                 f"LR {s['LR_features']} features, EOF-LR K={s['EOF_K']}", ha="center", va="top", fontsize=11.5)
        fig.text(0.5, 0.005, f"DDPM run {r['run']}", ha="center", fontsize=8, color="0.4")
        fig.tight_layout(rect=(0, 0.02, 1, 0.865))
        out = f"{ROOT}/Figures/compare_h{r['n_hist']}_{norm}_test.png"
        fig.savefig(out)
        print("wrote", out)


if __name__ == "__main__":
    main()
