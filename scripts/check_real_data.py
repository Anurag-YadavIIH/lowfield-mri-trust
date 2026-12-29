"""Check our assumptions on real M4Raw files: python scripts/check_real_data.py <h5 folder>

Runs in seconds on one or two subjects.
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from lfmri.data.repack import decode, encode, repack
from lfmri.data.volumes import ACQUIRED, acquired_columns, read_volume, rss, to_image


def main(folder: str) -> None:
    files = sorted(Path(folder).glob("*.h5"))[:8]
    if not files:
        raise SystemExit(f"no H5 files in {folder}")
    worst_image, worst_float16, gunzip = 0.0, 0.0, 0.0
    for path in files:
        start = time.perf_counter()
        volume = read_volume(path)
        gunzip += time.perf_counter() - start
        k = volume.kspace
        assert acquired_columns(k) == ACQUIRED[volume.id.contrast], volume.id

        with h5py.File(path) as f:
            stored_rss = f["reconstruction_rss"][()]
        image = rss(to_image(k))
        worst_image = max(worst_image, np.abs(image - stored_rss).max() / stored_rss.max())

        # Noise level from the outer corners of k-space, where signal is negligible.
        first, last = ACQUIRED[volume.id.contrast]
        corner = np.concatenate([k[:, :, :16, first : first + 16], k[:, :, -16:, last - 16 : last]])
        noise = np.concatenate([corner.real.ravel(), corner.imag.ravel()]).std()
        error = np.abs(decode(*encode(k)) - k)
        worst_float16 = max(worst_float16, float(np.sqrt((error**2).mean())) / noise)

    print(f"files checked: {len(files)}")
    print(f"image mismatch to stored RSS (max, relative): {worst_image:.1e}")
    print(f"float16 error / noise level (worst): {worst_float16:.1e}")
    print(f"H5 read with gunzip: {18 * len(files) / gunzip:.0f} slices/s per process")

    with tempfile.TemporaryDirectory(dir=Path(folder).parent) as tmp:
        manifest = repack(files, Path(tmp))
        shard = np.load(Path(tmp) / manifest["shards"][0]["name"], mmap_mode="r")
        order = np.random.default_rng(0).permutation(len(files) * 18)
        start = time.perf_counter()
        for i in order:
            np.array(shard[i // 18, i % 18])
        rate = len(order) / (time.perf_counter() - start)
        size = shard.nbytes / len(files)
        del shard
    print(f"shard read, random slices, cached: {rate:.0f} slices/s per process")
    print(f"repacked train + val estimate: {size * 1264 / 1e9:.1f} GB")


if __name__ == "__main__":
    main(sys.argv[1])
