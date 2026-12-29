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
OUT = ROOT / "report" / "figures" / "pilot_loss.png"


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
    for method, column, offset in (("zero_filled", "zf4", (0, 9)), ("cs", "cs4", (-20, -4))):
        name, color = METHODS[method]
        rates = [100 * np.mean(middle.select(size=s)[column] < 0.5) for s in sizes]
        ax.plot(range(len(sizes)), rates, color=color, lw=2, marker="o", ms=8, mec="white",
                mew=2, label=name, clip_on=False, zorder=3)  # fmt: skip
        ax.annotate(f"{rates[0]:.0f}%", (0, rates[0]), xytext=offset, color=SOFT,
                    textcoords="offset points", ha="center", fontsize=8.5)  # fmt: skip
    ax.set_xticks(range(len(sizes)), [f"{int(s)} mm" for s in sizes])
    ax.set_xlim(-0.3, len(sizes) - 0.7)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_xlabel("Lesion width")
    ax.set_title("Synthetic lesions that lost over half of their contrast, 4x")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(loc="upper right")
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
