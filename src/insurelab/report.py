"""Charts for the README. One measure per chart, one axis, direct labels where they fit."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .config import MODULE_LABELS, MODULES

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name)
    plt.close(fig)


def price_comparison(cmp, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    lo, hi = cmp.saving.quantile([0.002, 0.998])
    ax.hist(cmp.saving.clip(lo, hi), bins=60, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=INK, linewidth=1)
    share = (cmp.saving > 0).mean()
    ax.text(0.02, 0.92, f"{share:.0%} of customers pay less\nmedian saving {cmp.saving.median():.2f}m VND/year\n"
            f"{1 - share:.0%} pay more (higher-risk customers)", transform=ax.transAxes, ha="left", va="top", color=INK)
    ax.set_xlabel("Bundle price minus modular price (million VND per year)")
    ax.set_ylabel("Customers")
    ax.set_title("Most customers pay less when they can pick modules", loc="left", color=INK)
    _save(fig, out, "price_comparison.png")


def loss_ratio_by_design(des, target, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    labels = list(des.index)[::-1]
    vals = des.loss_ratio.values[::-1]
    colors = [ORANGE if v > target + 0.05 else BLUE for v in vals]
    ax.barh(labels, vals, color=colors, height=0.55)
    ax.axvline(target, color=INK, linestyle="--", linewidth=1)
    ax.text(target, -0.75, f" target {target:.0%}", color=INK, va="center")
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", color=INK)
    ax.set_xlim(0, max(vals) * 1.15)
    ax.set_ylim(-1.1, len(labels) - 0.5)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Loss ratio (claims / premium) in the launch year")
    ax.grid(axis="y", visible=False)
    ax.set_title("Flat module prices invite adverse selection; risk-rating fixes it", loc="left", color=INK)
    _save(fig, out, "loss_ratio_by_design.png")


def module_loss_ratios(mlr, target, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(mlr))
    w = 0.38
    ax.bar(x - w / 2, mlr.loss_ratio_flat, w, color=ORANGE, label="Flat price per module")
    ax.bar(x + w / 2, mlr.loss_ratio_risk, w, color=BLUE, label="Risk-rated price")
    ax.axhline(target, color=INK, linestyle="--", linewidth=1)
    ax.set_xticks(x, [m.replace("_", "\n") for m in mlr.module], fontsize=8.5)
    ax.set_ylabel("Loss ratio")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("Who self-selects: maternity and travel buyers are the riskiest", loc="left", color=INK)
    _save(fig, out, "module_loss_ratios.png")


def segment_heatmap(profile, names, out):
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#f2f2f2", ORANGE])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(names) + 1.4))
    vals = profile[MODULES].to_numpy()
    lim = np.log(4)  # colour saturates at 4x above or below average; the cell text shows the exact ratio
    im = ax.imshow(np.clip(vals, -lim, lim), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(MODULES)), [m.replace("_", "\n") for m in MODULES], fontsize=8.5)
    ax.set_yticks(range(len(names)), names)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            dark = vals[i, j] < -1.0
            ax.text(j, i, f"{np.exp(vals[i, j]):.1f}x", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=np.log([0.25, 0.5, 1, 2, 4]))
    cb.ax.set_yticklabels(["0.25x", "0.5x", "1x", "2x", "4x"])
    cb.set_label("Expected cost vs average customer")
    ax.set_title("Segments by need: expected claims relative to the average customer", loc="left", color=INK)
    _save(fig, out, "segments.png")


def recommender(res, out):
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    labels = list(res.index)[::-1]
    f1 = res.f1.values[::-1]
    ax.barh(labels, f1, color=[BLUE if "KNN" in l else "#a9c8ee" for l in labels], height=0.55)
    for i, v in enumerate(f1):
        ax.text(v + 0.005, i, f"F1 {v:.3f}  (recall {res.recall.values[::-1][i]:.0%})", va="center", color=INK)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 on held-out customers (did we suggest the modules they actually wanted?)")
    ax.grid(axis="y", visible=False)
    ax.set_title("KNN recommends modules better than one-size packs", loc="left", color=INK)
    _save(fig, out, "recommender.png")


def cumulative_profit(fin, out):
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    colors = {"Low uptake": YELLOW, "Base": BLUE, "High uptake": AQUA, "Base + claims +15%": ORANGE}
    for scen, g in fin.groupby("scenario", sort=False):
        ax.plot(g.year, g.cumulative_bn, marker="o", markersize=6, linewidth=2, color=colors[scen])
        ax.text(g.year.iloc[-1] + 0.06, g.cumulative_bn.iloc[-1], f"{scen}: {g.cumulative_bn.iloc[-1]:.1f}bn",
                va="center", color=INK)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks([1, 2, 3], ["Year 1", "Year 2", "Year 3"])
    ax.set_xlim(0.8, 4.2)
    ax.set_ylabel("Cumulative profit (billion VND)")
    ax.set_title("Breaks even in year 2 in the base case; a 15% claims miss wipes it out", loc="left", color=INK)
    _save(fig, out, "cumulative_profit.png")
