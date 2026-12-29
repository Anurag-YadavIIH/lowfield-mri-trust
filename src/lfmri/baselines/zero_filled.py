import torch

from ..physics.coils import coil_maps, combine
from ..physics.fft import ifft2c
from ..physics.masks import center_width


def recon_maps(masked: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Maps every reconstruction method uses, from the fully sampled centre only."""
    return coil_maps(masked, width=min(32, center_width(mask)))


def zero_filled(kspace: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Coil-combined magnitude image with missing lines left at zero."""
    masked = kspace * mask
    return combine(ifft2c(masked), recon_maps(masked, mask)).abs()
