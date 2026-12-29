"""Does aligning repetitions help? python scripts/check_alignment.py [h5 folder]

Compares each repetition with the first one, before and after alignment, on brain
slices. Independent noise sets a floor, so only the drop matters, not the level.
"""

from __future__ import annotations

import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import torch

from lfmri.config import resolve_paths
from lfmri.data.cases import average, group_files, load_case
from lfmri.physics import estimate_shift, shift_kspace

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    default = resolve_paths(repo_root=ROOT).data_root / "m4raw" / "train"
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = defaultdict(list)
    for (_study, contrast), files in group_files(folder).items():
        case = load_case(files, device)
        fixed = average([case.kspace])
        for aligned, (dy, dx, dz) in zip(case.references, case.shifts, strict=True):
            after = average([aligned])
            before = average([shift_kspace(aligned, dy, dx)])
            ry, rx = estimate_shift(fixed, after)
            errors = [float(((im - fixed)[3:15] ** 2).mean()) for im in (before, after)]
            rows[contrast].append((dy, dx, dz, ry, rx, 1 - errors[1] / errors[0]))
    print(
        "contrast  n | dy px (mean, max abs) | dx px (mean, max abs) | dz slices (max abs)", end=""
    )
    print(" | residual px (max) | squared difference removed")
    for contrast, values in rows.items():
        dy, dx, dz, ry, rx, gain = zip(*values, strict=True)
        print(
            f"{contrast:7} {len(values):3} | {st.mean(dy):+.2f}, {max(map(abs, dy)):.2f}"
            f"           | {st.mean(dx):+.2f}, {max(map(abs, dx)):.2f}"
            f"           | {max(map(abs, dz)):.2f}"
            f"                | {max(map(abs, ry + rx)):.2f}"
            f"              | {st.mean(gain):.0%}, range {min(gain):.0%} to {max(gain):.0%}"
        )


if __name__ == "__main__":
    main()
