"""One evaluation case: an input repetition and a reference built from the others."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch

from ..physics.align import estimate_shift, shift_kspace, through_plane_shift
from ..physics.coils import coil_maps, combine
from ..physics.fft import ifft2c
from .lock import UnlockToken
from .volumes import VolumeId, read_volume

REFERENCE_MAP_WIDTH = 32


@dataclass
class Case:
    study: str
    contrast: str
    kspace: torch.Tensor  # input repetition (slice, coil, frequency, phase)
    references: list[torch.Tensor]  # aligned k-space of the other repetitions
    shifts: list[tuple[float, float, float]]  # dy, dx in pixels, dz in slices

    def reference(self) -> torch.Tensor:
        return average(self.references)


def average(kspaces: list[torch.Tensor]) -> torch.Tensor:
    """Magnitude of the complex mean over repetitions.

    Each repetition is combined with its own maps, which removes its smooth phase.
    Averaging before taking the magnitude keeps the noise zero-mean; averaging
    magnitudes would keep the noise floor of a single scan.
    """
    images = [combine(ifft2c(k), coil_maps(k, REFERENCE_MAP_WIDTH)) for k in kspaces]
    return torch.stack(images).mean(0).abs()


def group_files(folder: Path) -> dict[tuple[str, str], list[Path]]:
    """H5 files by (study, contrast), ordered by repetition."""
    groups = defaultdict(list)
    for path in sorted(Path(folder).glob("*.h5")):
        vid = VolumeId.parse(path)
        groups[vid.study, vid.contrast].append(path)
    return dict(groups)


def load_case(
    files: list[Path],
    device: str | torch.device = "cpu",
    max_references: int | None = None,
    align: bool = True,
    unlock: UnlockToken | None = None,
) -> Case:
    """Use the first repetition as input and align the rest to it."""
    volumes = [read_volume(f, unlock) for f in files]
    if len(volumes) < 2:
        raise ValueError("need at least two repetitions")
    vid = volumes[0].id
    kspaces = [torch.from_numpy(v.kspace).to(device) for v in volumes]
    fixed = average(kspaces[:1])
    references, shifts = [], []
    for k in kspaces[1:][:max_references]:
        moving = average([k])
        dy, dx = estimate_shift(fixed, moving)
        shifts.append((dy, dx, through_plane_shift(fixed, moving)))
        references.append(shift_kspace(k, -dy, -dx) if align else k)
    return Case(vid.study, vid.contrast, kspaces[0], references, shifts)
