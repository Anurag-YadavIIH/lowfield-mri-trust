import zlib

import h5py
import numpy as np
import pytest

from lfmri.data.volumes import ACQUIRED, SHAPE, VolumeId, rss, to_image


@pytest.fixture
def make_volume(tmp_path):
    """Write a synthetic H5 file with the same layout as M4Raw."""

    def _make(name: str, folder="h5", patient="p0", columns=None):
        contrast = VolumeId.parse(name).contrast
        start, stop = columns or ACQUIRED[contrast]
        rng = np.random.default_rng(zlib.crc32(name.encode()))
        noise = rng.normal(size=(*SHAPE[:3], stop - start, 2)).astype(np.float32)
        kspace = np.zeros(SHAPE, np.complex64)
        kspace[..., start:stop] = noise[..., 0] + 1j * noise[..., 1]
        kspace[:, :, 128, 128] = 2500  # bright centre, like a real scan
        path = tmp_path / folder / f"{name}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as f:
            f["kspace"] = kspace
            f["reconstruction_rss"] = rss(to_image(kspace)).astype(np.float32)
            f.attrs["patient_id"] = patient
        return path, kspace

    return _make
