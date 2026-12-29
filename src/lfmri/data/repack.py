"""Repack H5 volumes into memory-mapped 16-bit shards for training.

Two training processes share four CPU cores, so gunzipping H5 files on the fly
would starve the GPUs. Shards keep only the acquired columns, are uncompressed,
and are shared between processes through the page cache.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..config.paths import MANIFEST, MANIFEST_KIND
from .splits import load_splits
from .volumes import ACQUIRED, SHAPE, acquired_columns, read_volume

COL_START, COL_STOP = 29, 227  # covers the acquired columns of every contrast
STORED_SHAPE = (SHAPE[0], SHAPE[1], SHAPE[2], COL_STOP - COL_START, 2)
PEAK = 2.0**14  # leaves headroom below the float16 maximum of 65504
ALLOWED = ("train", "val_a", "val_b")


def encode(kspace: np.ndarray) -> tuple[np.ndarray, float]:
    """Complex64 volume to scaled float16. Returns the array and the scale to undo it."""
    if np.any(kspace[..., :COL_START]) or np.any(kspace[..., COL_STOP:]):
        raise ValueError("data outside the stored columns")
    crop = kspace[..., COL_START:COL_STOP]
    parts = np.stack([crop.real, crop.imag], axis=-1)
    scale = float(np.abs(parts).max()) / PEAK
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("k-space is empty or not finite")
    return (parts / scale).astype(np.float16), scale


def decode(stored: np.ndarray, scale: float) -> np.ndarray:
    """Back to complex64 on the full 256-column grid."""
    parts = stored.astype(np.float32) * np.float32(scale)
    full = np.zeros((*stored.shape[:-2], SHAPE[-1]), np.complex64)
    full[..., COL_START:COL_STOP] = parts[..., 0] + 1j * parts[..., 1]
    return full


def repack(files: Sequence[Path], out_dir: Path, per_shard: int = 128) -> dict:
    """Write shards and a manifest. Refuses anything outside train and val."""
    splits = load_splits()
    owner = {s: name for name in ALLOWED for s in splits[name]}
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(files, key=lambda p: p.name)
    volumes, shards = [], []

    for start in range(0, len(files), per_shard):
        chunk = files[start : start + per_shard]
        name = f"shard_{start // per_shard:03d}.npy"
        array = np.lib.format.open_memmap(
            out_dir / name, mode="w+", dtype=np.float16, shape=(len(chunk), *STORED_SHAPE)
        )
        for index, path in enumerate(chunk):
            volume = read_volume(path)
            vid = volume.id
            if vid.study not in owner:
                raise ValueError(f"{vid} is not a train or val study")
            columns = acquired_columns(volume.kspace)
            if columns != ACQUIRED[vid.contrast]:
                raise ValueError(f"{vid}: acquired columns {columns}")
            array[index], scale = encode(volume.kspace)
            volumes.append(
                {
                    "id": str(vid),
                    "study": vid.study,
                    "contrast": vid.contrast,
                    "rep": vid.rep,
                    "split": owner[vid.study],
                    "patient_id": volume.patient_id,
                    "shard": name,
                    "index": index,
                    "scale": scale,
                }
            )
        array.flush()
        del array
        digest = hashlib.sha256()
        with open(out_dir / name, "rb") as f:
            while block := f.read(8 * 1024 * 1024):
                digest.update(block)
        shards.append({"name": name, "sha256": digest.hexdigest()})
        print(f"{name}: {len(volumes)}/{len(files)} volumes", flush=True)

    manifest = {
        "kind": MANIFEST_KIND,
        "version": 1,
        "source": "M4Raw v1.6, doi:10.5281/zenodo.8056074, CC BY 4.0, repacked",
        "columns": [COL_START, COL_STOP],
        "shards": shards,
        "volumes": volumes,
    }
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest
