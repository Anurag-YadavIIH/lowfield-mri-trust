"""Image metrics on magnitude images shaped (slice, frequency, phase)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

WINDOW = 7


def ssim_map(image: torch.Tensor, reference: torch.Tensor, data_range: float) -> torch.Tensor:
    """SSIM with a 7x7 uniform window, as in fastMRI and scikit-image. Valid region only."""
    x, y = image[:, None].double(), reference[:, None].double()
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    n = WINDOW * WINDOW

    def mean(t):
        return F.avg_pool2d(t, WINDOW, stride=1)

    mx, my = mean(x), mean(y)
    unbiased = n / (n - 1)
    vx = (mean(x * x) - mx * mx) * unbiased
    vy = (mean(y * y) - my * my) * unbiased
    cov = (mean(x * y) - mx * my) * unbiased
    score = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx**2 + my**2 + c1) * (vx + vy + c2))
    return score[:, 0]


def slice_metrics(
    image: torch.Tensor, reference: torch.Tensor, head: torch.Tensor, peak: float
) -> dict[str, torch.Tensor]:
    """Per-slice metrics. `peak` is the maximum of the whole reference volume,
    not of the slices passed in, so scores do not depend on slice selection."""
    ssim = ssim_map(image, reference, peak)
    pad = WINDOW // 2
    inner = head[:, pad:-pad, pad:-pad].double()
    error = (image - reference).double() ** 2
    outside = head.double()
    return {
        "ssim": ssim.mean((1, 2)),
        "ssim_head": (ssim * inner).sum((1, 2)) / inner.sum((1, 2)).clamp_min(1),
        "psnr": 10 * torch.log10(peak**2 / error.mean((1, 2))),
        "psnr_head": 10
        * torch.log10(peak**2 / ((error * outside).sum((1, 2)) / outside.sum((1, 2)).clamp_min(1))),
        "nmse": error.sum((1, 2)) / (reference.double() ** 2).sum((1, 2)),
    }


def lesion_recovery(
    with_lesion: torch.Tensor,
    without_lesion: torch.Tensor,
    ref_with: torch.Tensor,
    ref_without: torch.Tensor,
    profile: torch.Tensor,
) -> torch.Tensor:
    """Share of the reference lesion contrast kept by a reconstruction, per slice.

    Both differences share the same noise and mask, so only the lesion response remains.
    """
    core = (profile > 0.5).to(with_lesion.dtype)
    kept = ((with_lesion - without_lesion) * core).sum((-2, -1))
    true = ((ref_with - ref_without) * core).sum((-2, -1))
    return kept / true
