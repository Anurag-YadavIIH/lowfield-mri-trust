"""A smooth head-like object and four coils, for tests."""

import torch

from lfmri.data.volumes import ACQUIRED
from lfmri.physics import fft2c


def phantom(n_slices=3):
    """Smooth head-like object seen by four smooth complex coils."""
    y, x = torch.meshgrid(torch.arange(256) - 128.0, torch.arange(256) - 128.0, indexing="ij")
    image = torch.zeros(n_slices, 256, 256)
    for s in range(n_slices):
        head = torch.sigmoid((95 - torch.sqrt(y**2 + (x * 1.25) ** 2)) / 1.5)
        blob = torch.exp(-((y - 20) ** 2 + (x + 25 + 6 * s) ** 2) / 300)
        ring = torch.exp(-((torch.sqrt(y**2 + x**2) - 50) ** 2) / 40)
        image[s] = 60 * head + 40 * blob * head - 25 * ring * head
    coils = []
    for cy, cx in ((-120, 0), (120, 0), (0, -120), (0, 120)):
        size = torch.exp(-((y - cy) ** 2 + (x - cx) ** 2) / 30000)
        coils.append(torch.polar(size, (y * cx - x * cy) / 40000))
    maps = torch.stack(coils)
    maps = maps / torch.linalg.vector_norm(maps, dim=0, keepdim=True)
    return image, maps


def acquire(image, maps, contrast="T1", noise=0.0):
    kspace = fft2c(maps * image[:, None].to(torch.complex64))
    if noise:
        g = torch.Generator().manual_seed(0)
        kspace = kspace + noise * torch.view_as_complex(torch.randn(*kspace.shape, 2, generator=g))
    start, stop = ACQUIRED[contrast]
    kspace[..., :start] = 0
    kspace[..., stop:] = 0
    return kspace
