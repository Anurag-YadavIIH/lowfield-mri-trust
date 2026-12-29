"""Report figures. Colours follow the method, never its rank."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from .analysis import Plan, Table

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SOFT, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
METHODS = {
    "unrolled": ("Unrolled network", "#257de0"),
    "unet": ("U-Net", "#f47230"),
    "cs": ("Compressed sensing", "#00b894"),
    "zero_filled": ("Zero-filled", "#8c8c8c"),
}
# Keeps labels readable where points pass behind them.
BACKING = {"fc": "white", "ec": "none", "pad": 0.8, "alpha": 0.85}
LOST, KEPT = "#f47230", "#257de0"

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": SOFT,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlesize": 10,
        "axes.titlelocation": "left",
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "legend.frameon": False,
        "savefig.dpi": 200,
    }
)


def _reference_line(ax, value: float, text: str) -> None:
    ax.axhline(value, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.annotate(
        text, (1, value), xycoords=("axes fraction", "data"), xytext=(0, 3),
        textcoords="offset points", ha="right", va="bottom", color=SOFT, fontsize=8,
        zorder=5, bbox=BACKING,
    )  # fmt: skip


def loss_by_size(lesions: Table, plan: Plan, path: Path) -> None:
    """Share of visible lesions lost against lesion size, one panel per acceleration."""
    sizes = np.unique(lesions["size"])
    accelerations = np.unique(lesions["acc"])
    fig, axes = plt.subplots(1, len(accelerations), figsize=(6.6, 2.9), sharey=True, squeeze=False)
    for ax, acc in zip(axes[0], accelerations, strict=True):
        for method, (label, color) in METHODS.items():
            rates = []
            for size in sizes:
                part = lesions.select(method=method, acc=acc, size=size)
                part = part.where(part["cnr"] >= plan.min_cnr)
                rates.append(100 * np.mean(part["kept"] < plan.lost_below) if len(part) else np.nan)
            ax.plot(
                range(len(sizes)), rates, color=color, lw=2, marker="o", ms=7, mec="white",
                mew=1.5, label=label, clip_on=False,
            )  # fmt: skip
        ax.set_title(f"{int(acc)}x acceleration")
        ax.set_xticks(range(len(sizes)), [f"{int(s)} mm" for s in sizes])
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
    axes[0][0].set_ylabel("Visible lesions lost")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def _primary(lesions: Table, plan: Plan) -> Table:
    part = lesions.select(method=plan.method, acc=plan.acc, size=plan.size, level=plan.level)
    return part.where(part["cnr"] >= plan.min_cnr)


def ssim_against_kept(lesions: Table, thresholds: dict, plan: Plan, path: Path) -> None:
    """Does a good SSIM mean the lesion is still there? One panel per contrast."""
    part = _primary(lesions, plan)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    for ax, contrast in zip(axes, ("T1", "T2", "FLAIR"), strict=True):
        rows = part.select(contrast=contrast)
        good = thresholds[f"{plan.method}/{contrast}/{plan.acc}x"]["ssim"]
        ax.axvline(good, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        ax.annotate(
            f"good SSIM from {good:.2f}", (good, 1), xycoords=("data", "axes fraction"),
            xytext=(3, -2), textcoords="offset points", va="top", color=SOFT, fontsize=7.5,
            zorder=5, bbox=BACKING,
        )  # fmt: skip
        ax.scatter(rows["ssim"], 100 * rows["kept"], s=26, c=KEPT, ec="white", lw=1, zorder=3)
        _reference_line(ax, 100 * plan.lost_below, f"lost below {plan.lost_below:.0%}")
        ax.set_title(contrast)
        ax.set_xlabel("SSIM of the slice (head)")
        ax.set_ylim(0, 110)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.margins(x=0.12)
        ax.locator_params(axis="x", nbins=4)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Lesion contrast kept")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def disagreement_by_outcome(lesions: Table, thresholds: dict, plan: Plan, path: Path) -> None:
    """Ensemble disagreement at lost and kept lesions, one panel per contrast."""
    part = _primary(lesions, plan)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.7), sharey=True)
    rng = np.random.default_rng(0)
    top = 100 * float(np.nanmax(part["disagreement"])) * 1.25
    for ax, contrast in zip(axes, ("T1", "T2", "FLAIR"), strict=True):
        rows = part.select(contrast=contrast)
        lost = rows["kept"] < plan.lost_below
        for x, (chosen, color) in enumerate(((lost, LOST), (~lost, KEPT))):
            values = 100 * rows["disagreement"][chosen]
            jitter = rng.uniform(-0.18, 0.18, len(values))
            ax.scatter(x + jitter, values, s=26, c=color, ec="white", lw=1, zorder=3)
            if len(values):
                ax.plot([x - 0.3, x + 0.3], [np.median(values)] * 2, color=INK, lw=2, zorder=4)
        flag = 100 * thresholds[f"{plan.method}/{contrast}/{plan.acc}x"]["flag"]
        _reference_line(ax, flag, f"flag from {flag:.1f}%")
        ax.set_title(contrast)
        ax.set_xticks([0, 1], [f"Lost (n={lost.sum()})", f"Kept (n={(~lost).sum()})"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, max(top, flag * 1.2))
        ax.yaxis.set_major_formatter("{x:.1f}%")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Ensemble disagreement")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
