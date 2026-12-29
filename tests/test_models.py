from pathlib import Path

import pytest
import torch

from lfmri.baselines import zero_filled
from lfmri.config import load_config
from lfmri.config.schema import UNetConfig, UnrolledConfig
from lfmri.models import build_model, prepare_input, reconstruct
from lfmri.physics import case_mask, combine, fft2c

from .phantom import acquire, phantom

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def scan():
    image, maps = phantom(2)
    return acquire(image, maps, noise=1.0)


def masks_2x_4x():
    return torch.stack(
        [case_mask("2022061001", "T1", 2, 0.16), case_mask("2022061001", "T1", 4, 0.08)]
    )


@pytest.mark.parametrize("name, low, high", [("unet", 1.8e6, 2.1e6), ("unrolled", 2.7e6, 3.2e6)])
def test_shipped_models_have_the_planned_size(name, low, high):
    model = build_model(load_config(CONFIGS / f"{name}.yaml").model)
    assert low < sum(p.numel() for p in model.parameters()) < high


def test_untrained_unet_returns_the_zero_filled_image(scan):
    model = build_model(UNetConfig(kind="unet", channels=4, pools=2)).eval()
    mask = masks_2x_4x()[1]
    assert torch.allclose(
        reconstruct(model, scan, mask), zero_filled(scan, mask), rtol=1e-3, atol=1e-3
    )


def test_untrained_cascades_move_towards_the_measured_data(scan):
    masks = masks_2x_4x()
    kspace, maps, _ = prepare_input(scan * masks[:, None, None], masks)

    def misfit(cascades):
        model = build_model(UnrolledConfig(kind="unrolled", cascades=cascades, channels=4, pools=2))
        # The magnitude is close to the complex image because the maps carry its phase.
        image = model(kspace, masks, maps).detach()
        return float((fft2c(maps * image[:, None]) * masks[:, None, None] - kspace).norm())

    assert misfit(6) < misfit(1)


@pytest.mark.parametrize("kind", ["unet", "unrolled"])
def test_output_scales_with_the_input_and_ignores_unsampled_lines(scan, kind):
    config = (
        UNetConfig(kind="unet", channels=4, pools=2)
        if kind == "unet"
        else UnrolledConfig(kind="unrolled", cascades=2, channels=4, pools=2)
    )
    torch.manual_seed(0)
    model = build_model(config).eval()
    for p in model.parameters():
        if p.ndim == 4 and not p.any():
            torch.nn.init.normal_(p, std=0.1)  # wake up the zero-initialised layers
    mask = masks_2x_4x()[1]
    out = reconstruct(model, scan, mask)
    assert torch.allclose(reconstruct(model, 1000 * scan, mask), 1000 * out, rtol=1e-3, atol=1.0)
    leaked = scan + 50 * (~mask) * torch.ones_like(scan)
    assert torch.equal(reconstruct(model, leaked, mask), out)


def test_mixed_accelerations_in_a_batch_match_single_slices(scan):
    masks = masks_2x_4x()
    masked = scan * masks[:, None, None]
    together = prepare_input(masked, masks)
    for i in range(2):
        alone = prepare_input(masked[i : i + 1], masks[i : i + 1])
        for a, b in zip(together, alone, strict=True):
            assert torch.allclose(a[i : i + 1], b, rtol=1e-5, atol=1e-6)


def test_combine_and_forward_model_are_adjoint(scan):
    """The data consistency step needs the exact adjoint of its forward model."""
    from lfmri.physics import ifft2c

    masks = masks_2x_4x()
    _, maps, _ = prepare_input(scan * masks[:, None, None], masks)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 256, 256, dtype=torch.complex64, generator=g)
    y = torch.randn(2, 4, 256, 256, dtype=torch.complex64, generator=g)
    lines = masks[:, None, None]
    left = torch.vdot((fft2c(maps * x[:, None]) * lines).flatten(), y.flatten())
    right = torch.vdot(x.flatten(), combine(ifft2c(y * lines), maps).flatten())
    assert abs(left - right) < 1e-3 * abs(left)
