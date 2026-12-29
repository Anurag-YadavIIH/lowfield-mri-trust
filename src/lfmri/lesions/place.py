"""Choosing lesion sites in homogeneous white matter, without a segmentation model."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from .insert import PIXEL_MM


def _otsu(values: np.ndarray, bins: int = 256) -> float:
    counts, edges = np.histogram(values, bins)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(counts)
    w1 = w0[-1] - w0
    m0 = np.cumsum(counts * centers)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m0 / w0 - (m0[-1] - m0) / w1) ** 2
    return float(centers[np.nanargmax(between)])


def head_mask(volume: np.ndarray) -> np.ndarray:
    """Head per slice: threshold, largest component, holes filled."""
    smooth = ndi.gaussian_filter(volume, (0, 2, 2))
    foreground = smooth > 0.5 * _otsu(smooth.ravel())
    out = np.zeros_like(foreground)
    for i, plane in enumerate(foreground):
        plane = ndi.binary_closing(np.pad(plane, 8), iterations=5)[8:-8, 8:-8]
        labels, count = ndi.label(plane)
        if count:
            sizes = np.bincount(labels.ravel())[1:]
            out[i] = ndi.binary_fill_holes(labels == 1 + sizes.argmax())
    return out


def brain_like_mask(head: np.ndarray, margin_mm: float = 22.0) -> np.ndarray:
    """Head minus a rim that covers scalp, fat, skull and most of the cortex."""
    distance = np.stack([ndi.distance_transform_edt(np.pad(p, 1))[1:-1, 1:-1] for p in head])
    return distance * PIXEL_MM > margin_mm


def white_matter(
    t1: np.ndarray, t2: np.ndarray, share: float = 0.4
) -> tuple[np.ndarray, np.ndarray]:
    """Approximate white matter: the top `share` of the T1/T2 ratio inside the brain.

    Returns the tissue mask and the brain-like region it was taken from.
    """
    inside = brain_like_mask(head_mask(t1))
    smooth = [ndi.gaussian_filter(v, (0, 2, 2)) for v in (t1, t2)]
    ratio = smooth[0] / np.maximum(smooth[1], 0.02 * smooth[1].max())
    white = np.zeros_like(inside)
    for s, region in enumerate(inside):
        if region.any():
            white[s] = region & (ratio[s] > np.quantile(ratio[s][region], 1 - share))
    return white, inside


def choose_sites(
    references: dict[str, np.ndarray],
    slices: list[int],
    per_slice: int = 1,
    patch_mm: float = 14.0,
    min_gap_mm: float = 30.0,
) -> dict[int, list[tuple[int, int]]]:
    """Most homogeneous white-matter sites, shared by all contrasts of a subject.

    `references` maps T1, T2 and FLAIR to volumes. White matter has the highest
    T1/T2 ratio in the brain; the ratio also cancels coil shading, which T1 alone
    does not. A site must lie in that tissue and be homogeneous in every contrast
    over a disc of `patch_mm`.
    The choice is deterministic and uses fully sampled references only.
    """
    white, inside = white_matter(references["T1"], references["T2"])
    radius = int(round(patch_mm / 2 / PIXEL_MM))
    grid = np.hypot(*np.mgrid[-radius : radius + 1, -radius : radius + 1])
    kernel = (grid <= radius).astype(np.float32)
    kernel /= kernel.sum()

    sites: dict[int, list[tuple[int, int]]] = {}
    for s in slices:
        region = inside[s]
        if region.sum() < 200:
            sites[s] = []
            continue
        ok = ndi.convolve(white[s].astype(np.float32), kernel, mode="constant") > 0.9
        cost = np.zeros(region.shape, np.float32)
        for volume in references.values():
            plane = volume[s].astype(np.float32)
            mean = ndi.convolve(plane, kernel, mode="nearest")
            square = ndi.convolve(plane * plane, kernel, mode="nearest")
            spread = np.sqrt(np.clip(square - mean * mean, 0, None))
            cost = np.maximum(cost, spread / np.maximum(mean, 1e-6))
        cost[~ok] = np.inf
        found: list[tuple[int, int]] = []
        yy, xx = np.mgrid[: region.shape[0], : region.shape[1]]
        while len(found) < per_slice and np.isfinite(cost).any():
            y, x = np.unravel_index(int(np.argmin(cost)), cost.shape)
            found.append((int(y), int(x)))
            cost[np.hypot(yy - y, xx - x) * PIXEL_MM < min_gap_mm] = np.inf
        sites[s] = found
    return sites
