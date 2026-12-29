"""Coil sensitivity maps from the centre of k-space.

Maps are normalised to unit root-sum-of-squares and carry the smooth image phase,
so a combined image is close to real and positive.
"""

import torch

from .fft import ifft2c


def _window(width: int, n: int, device) -> torch.Tensor:
    """Hamming window over the `width` samples around DC, zero elsewhere."""
    offset = torch.arange(n, device=device, dtype=torch.float32) - n // 2
    inside = (offset >= -(width // 2)) & (offset < width - width // 2)
    return torch.where(inside, 0.54 + 0.46 * torch.cos(2 * torch.pi * offset / width), 0.0)


def coil_maps(kspace: torch.Tensor, width: int, fe_width: int = 32) -> torch.Tensor:
    """Maps for k-space shaped (..., coil, frequency, phase).

    `width` is along phase encoding and must not exceed the fully sampled centre.
    Frequency encoding is always fully sampled, so its width is independent. Tying
    it to a narrow centre let bright scalp fat corrupt the T1 maps at 4x.
    """
    n_fe, n_pe = kspace.shape[-2:]
    window = _window(fe_width, n_fe, kspace.device)[:, None] * _window(width, n_pe, kspace.device)
    low = ifft2c(kspace * window)
    norm = torch.linalg.vector_norm(low, dim=-3, keepdim=True)
    return low / norm.clamp_min(1e-12)


def combine(coil_images: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
    return (maps.conj() * coil_images).sum(-3)
