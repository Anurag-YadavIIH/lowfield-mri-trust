"""Draw the pilot figure and print the baseline and pilot numbers quoted in the documents.

    python scripts/pilot_report.py

Reads runs/baselines/val_a.csv and runs/lesion_pilot/pilot.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from lfmri.config import resolve_paths
from lfmri.eval.analysis import Table
from lfmri.eval.figures import GRID, METHODS, SOFT, plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures" / "pilot_contrast.png"


def read(path: Path) -> Table:
    names = ("study", "contrast", "method")
    columns = Table.read(path).columns
    return Table({k: v if k in names else v.astype(float) for k, v in columns.items()})


def baselines(table: Table, weights: dict) -> None:
    print("| Contrast | Speed-up | Method | SSIM | PSNR (dB) |\n|---|---|---|---|---|")
    for contrast in ("T1", "T2", "FLAIR"):
        for acc in (1, 2, 4):
            for method in ("full", "zero_filled", "cs"):
                part = table.select(contrast=contrast, acc=acc, method=method)
                if method == "cs" and len(part):  # the file holds every weight tried
                    part = part.where(np.isclose(part["weight"], weights[contrast][acc]))
                if not len(part):
                    continue
                studies = np.unique(part["study"])
                ssim, psnr = (
                    np.mean([part.select(study=s)[m].mean() for s in studies])
                    for m in ("ssim_head", "psnr_head")
                )
                print(f"| {contrast} | {acc}x | {method} | {ssim:.3f} | {psnr:.2f} |")
    print(f"subjects: {len(np.unique(table['study']))}")


def pilot(table: Table) -> None:
    print("\nshare lost, by contrast change, speed-up, method and size")
    for level in np.unique(table["level"]):
        for acc in (2, 4):
            for column in (f"zf{acc}", f"cs{acc}"):
                cells = []
                for size in np.unique(table["size"]):
                    kept = table.select(level=level, size=size)[column]
                    cells.append(f"{int(size)} mm {np.sum(kept < 0.5)}/{len(kept)}")
                print(f"level {int(level)} {column}: " + ", ".join(cells))

    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    sizes = np.unique(table["size"])
    middle = table.select(level=1)
    print("\ncontrast kept at 4x, medium: mean (10th to 90th percentile), lost at 40/50/60%")
    for method, column, dx in (("zero_filled", "zf4", -0.05), ("cs", "cs4", 0.05)):
        name, color = METHODS[method]
        kept = [100 * middle.select(size=s)[column] for s in sizes]
        mean = np.array([k.mean() for k in kept])
        low, high = np.array([np.percentile(k, [10, 90]) for k in kept]).T
        x = np.arange(len(sizes)) + dx
        ax.vlines(x, low, high, color=color, lw=2, alpha=0.5)
        ax.plot(x, mean, color=color, lw=2, marker="o", ms=8, mec="white", mew=2, label=name)
        for s, k, m, a, b in zip(sizes, kept, mean, low, high, strict=True):
            lost = "/".join(str(int(np.sum(k < cut))) for cut in (40, 50, 60))
            print(f"{column} {int(s)} mm: {m:.0f}% ({a:.0f} to {b:.0f}), lost {lost} of {len(k)}")
    ax.axhline(50, color=SOFT, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
    ax.annotate("counted as lost below 50%", (len(sizes) - 0.7, 50), xytext=(0, -4), color=SOFT,
                textcoords="offset points", ha="right", va="top", fontsize=8)  # fmt: skip
    ax.set_xticks(range(len(sizes)), [f"{int(s)} mm" for s in sizes])
    ax.set_xlim(-0.3, len(sizes) - 0.7)
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel("Lesion width")
    ax.set_title("Lesion contrast kept at 4x speed")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.02))
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)


def main() -> None:
    runs = resolve_paths(repo_root=ROOT).out_root
    weights = yaml.safe_load((runs / "baselines" / "cs_weights.yaml").read_text())
    baselines(read(runs / "baselines" / "val_a.csv"), weights)
    pilot(read(runs / "lesion_pilot" / "pilot.csv"))


if __name__ == "__main__":
    main()
