"""Reading single M4Raw volumes. Every read goes through the test lock."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from .lock import UnlockToken, guard

SHAPE = (18, 4, 256, 256)  # slice, coil, frequency encoding, phase encoding
# Acquired phase-encoding columns; the rest of the 256 are zero-filled.
ACQUIRED = {"T1": (30, 225), "T2": (30, 225), "FLAIR": (29, 227)}

_NAME = re.compile(r"^(?P<study>\d{10})_(?P<contrast>T1|T2|FLAIR)(?P<rep>\d{2})$")


@dataclass(frozen=True, order=True)
class VolumeId:
    study: str
    contrast: str
    rep: int

    @classmethod
    def parse(cls, path: str | Path) -> VolumeId:
        stem = Path(str(path).replace("\\", "/")).stem
        match = _NAME.match(stem)
        if not match:
            raise ValueError(f"not an M4Raw volume name: {stem!r}")
        return cls(match["study"], match["contrast"], int(match["rep"]))

    def __str__(self) -> str:
        return f"{self.study}_{self.contrast}{self.rep:02d}"


@dataclass(frozen=True)
class Volume:
    id: VolumeId
    kspace: np.ndarray
    patient_id: str


def read_volume(path: str | Path, unlock: UnlockToken | None = None) -> Volume:
    vid = VolumeId.parse(path)
    guard(vid.study, path, unlock)
    with h5py.File(path, "r") as f:
        kspace = f["kspace"][()]
        patient_id = str(f.attrs["patient_id"])
    if kspace.shape != SHAPE or kspace.dtype != np.complex64:
        raise ValueError(f"{vid}: unexpected k-space {kspace.shape} {kspace.dtype}")
    return Volume(vid, kspace, patient_id)


def acquired_columns(kspace: np.ndarray) -> tuple[int, int]:
    """Half-open range of phase-encoding columns that hold data."""
    filled = np.flatnonzero(np.any(kspace != 0, axis=tuple(range(kspace.ndim - 1))))
    if filled.size == 0:
        raise ValueError("k-space is empty")
    start, stop = int(filled[0]), int(filled[-1]) + 1
    if filled.size != stop - start:
        raise ValueError("acquired columns are not contiguous")
    return start, stop


def to_image(kspace: np.ndarray) -> np.ndarray:
    """Centred orthonormal inverse FFT, matching the stored M4Raw images."""
    axes = (-2, -1)
    shifted = np.fft.ifftshift(kspace, axes=axes)
    return np.fft.fftshift(np.fft.ifft2(shifted, norm="ortho"), axes=axes)


def rss(coil_images: np.ndarray, coil_axis: int = 1) -> np.ndarray:
    return np.sqrt(np.sum(np.abs(coil_images) ** 2, axis=coil_axis))
