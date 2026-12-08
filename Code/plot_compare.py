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
NORM_SHORT = {"per_lev": "per-level z-score", "global": "whole-field z-score"}  # figure titles: keywords only


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True)
    a = p.parse_args()

    methods = (("DDPM", "o-", "C0"), ("LR", "s-", "C1"), ("EOF-LR", "^-", "C2"), ("LLR", "v-", "C3"))
    res = [json.load(open(f"{ROOT}/runs/{r}/eval_compare_test.json")) for r in a.runs]
    xmax = max(max(r[m]["per_level_coslat"]["rmse_ratio"]) for r in res for m, _, _ in methods) * 1.05
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 13})
    for r in res:
        norm = r.get("norm", "per_lev")
        anom = r.get("target", "full") == "anomaly"
        fig, ax = plt.subplots(figsize=(7.5, 6.6), dpi=130)
        for m, mk, col in methods:
            pl, c = r[m]["per_level_coslat"], r[m]["coslat"]
            ax.plot(pl["rmse_ratio"], r["lev"], mk, color=col, ms=5, label=f"{m}  {c['rmse']:.2f} ({c['rmse_ratio']:.2f})")
        ax.set_xlim(0, xmax)
        ax.axvline(1, color="0.6", lw=0.8, ls="--")
        ax.set_xlabel("RMSE / climatology RMSE  (lower is better)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=10, title="RMSE in m$^2$/s$^2$, all levels (ratio)", title_fontsize=10)
        ax.set_ylabel("sigma")
        ax.invert_yaxis()
        s = r["settings"]
        fig.suptitle(f"Input {r['window'].split(' (')[0]}  |  {NORM_SHORT[norm]}" + ("\nDDPM output: [u'v'] anomaly" if anom else ""),
                     fontsize=18, fontweight="bold")
        fig.text(0.5, 0.005, f"test, {r['n_cases']} cases, cos(lat) weighted | {r['run']}",
                 ha="center", fontsize=8, color="0.4")
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        out = f"{ROOT}/Figures/compare_h{r['n_hist']}_{norm}{'_anom' if anom else ''}_test.png"
        fig.savefig(out)
        print("wrote", out)


if __name__ == "__main__":
    main()
