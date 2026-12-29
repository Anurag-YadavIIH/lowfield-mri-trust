"""1D phase-encoding masks.

Acceleration counts only the lines the scanner acquired (195 or 198), never the
zero-filled ones, so "4x" really means a quarter of the scan.
"""

from __future__ import annotations

import zlib

import numpy as np
import torch

from ..data.volumes import ACQUIRED

N_COLUMNS = 256
DC = N_COLUMNS // 2


def line_mask(
    contrast: str,
    acceleration: int,
    center_fraction: float,
    rng: np.random.Generator,
    density_power: float = 2.0,
) -> torch.Tensor:
    """Boolean mask over the 256 columns: a full centre plus random outer lines.

    Outer lines are denser near the centre; `density_power` 0 makes them uniform.
    """
    start, stop = ACQUIRED[contrast]
    n_lines = stop - start
    n_total = round(n_lines / acceleration)
    n_center = max(2, round(n_lines * center_fraction))
    if n_center > n_total:
        raise ValueError("the centre alone exceeds the line budget")

    mask = np.zeros(N_COLUMNS, bool)
    first = DC - n_center // 2
    mask[first : first + n_center] = True
    outer = np.array([c for c in range(start, stop) if not mask[c]])
    radius = np.abs(outer - DC) / (max(DC - start, stop - DC) + 1)
    weight = (1 - radius) ** density_power
    picked = rng.choice(outer, n_total - n_center, replace=False, p=weight / weight.sum())
    mask[picked] = True
    return torch.from_numpy(mask)


def case_mask(
    study: str,
    contrast: str,
    acceleration: int,
    center_fraction: float,
    density_power: float = 2.0,
) -> torch.Tensor:
    """The evaluation mask for one subject and contrast. Every method gets the same one."""
    seed = zlib.crc32(f"{study}-{contrast}-{acceleration}".encode())
    rng = np.random.default_rng(seed)
    return line_mask(contrast, acceleration, center_fraction, rng, density_power)


def center_width(mask: torch.Tensor) -> int:
    """Width of the largest fully sampled block that is symmetric around the centre."""
    columns = mask.cpu().numpy()
    left = right = DC
    while left > 0 and columns[left - 1]:
        left -= 1
    while right < N_COLUMNS and columns[right]:
        right += 1
    return 2 * min(DC - left, right - DC)
