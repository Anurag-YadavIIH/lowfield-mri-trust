"""In-plane alignment between repetitions.

M4Raw estimates motion between repetitions but does not correct it. A shift is
applied as a linear phase in k-space, so no interpolation blurs the reference.
Rotation and through-plane motion are measured or left, never corrected.
"""

import torch

from .fft import fft2c


def _frequencies(n: int, device) -> torch.Tensor:
    return (torch.arange(n, device=device, dtype=torch.float64) - n // 2) / n


def shift_kspace(kspace: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    """Move the image by +dy pixels along frequency and +dx along phase encoding."""
    n_fe, n_pe = kspace.shape[-2:]
    phase = _frequencies(n_fe, kspace.device)[:, None] * dy + _frequencies(n_pe, kspace.device) * dx
    ramp = torch.polar(torch.ones_like(phase), -2 * torch.pi * phase)
    return kspace * ramp.to(kspace.dtype)


def estimate_shift(
    fixed: torch.Tensor, moving: torch.Tensor, max_shift: float = 8.0
) -> tuple[float, float]:
    """Shift (dy, dx) of `moving` relative to `fixed`, one value for the whole volume.

    Both are magnitude images (slice, frequency, phase). The cross-correlation is
    summed over slices and searched on a 0.5 px grid, then a 0.02 px grid.
    Undo the motion with `shift_kspace(k, -dy, -dx)`.
    """
    cross = (fft2c(fixed.to(torch.complex64)) * fft2c(moving.to(torch.complex64)).conj()).sum(0)
    cross = cross.to(torch.complex128)
    n_fe, n_pe = cross.shape
    fy, fx = _frequencies(n_fe, cross.device), _frequencies(n_pe, cross.device)

    def search(cy: float, cx: float, half: float, step: float) -> tuple[float, float]:
        count = round(half / step)
        offsets = torch.arange(-count, count + 1, device=cross.device, dtype=torch.float64) * step
        ys, xs = cy + offsets, cx + offsets
        ey = torch.polar(
            torch.ones(len(ys), n_fe, device=cross.device, dtype=torch.float64),
            -2 * torch.pi * ys[:, None] * fy,
        )
        ex = torch.polar(
            torch.ones(len(xs), n_pe, device=cross.device, dtype=torch.float64),
            -2 * torch.pi * xs[:, None] * fx,
        )
        score = (ey @ cross @ ex.T).real
        best = int(score.argmax())
        return float(ys[best // len(xs)]), float(xs[best % len(xs)])

    coarse = search(0.0, 0.0, max_shift, 0.5)
    return search(*coarse, 0.6, 0.02)


def through_plane_shift(fixed: torch.Tensor, moving: torch.Tensor) -> float:
    """Shift along the slice axis in slices, from a parabola through three correlations."""

    def corr(offset: int) -> float:
        n = fixed.shape[0]
        a = fixed[max(0, -offset) : n - max(0, offset)].flatten()
        b = moving[max(0, offset) : n + min(0, offset)].flatten()
        a, b = a - a.mean(), b - b.mean()
        return float((a @ b) / (a.norm() * b.norm()))

    left, middle, right = corr(-1), corr(0), corr(1)
    curvature = left - 2 * middle + right
    return 0.0 if curvature >= 0 else 0.5 * (left - right) / curvature
