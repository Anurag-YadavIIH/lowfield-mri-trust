import numpy as np
import pytest
import torch

from lfmri.baselines import compressed_sensing, zero_filled
from lfmri.baselines.cs import _filters, dwt, idwt
from lfmri.baselines.zero_filled import recon_maps
from lfmri.data.volumes import ACQUIRED, to_image
from lfmri.eval.metrics import lesion_recovery, slice_metrics, ssim_map
from lfmri.lesions import disc_profile, insert_lesion
from lfmri.lesions.insert import PIXEL_MM
from lfmri.physics import case_mask, coil_maps, combine, estimate_shift, fft2c, ifft2c, shift_kspace
from lfmri.physics.align import through_plane_shift
from lfmri.physics.masks import center_width

from .phantom import acquire, phantom


def test_fft_matches_the_checked_numpy_version():
    k = torch.view_as_complex(torch.randn(2, 4, 256, 256, 2))
    assert np.allclose(ifft2c(k).numpy(), to_image(k.numpy()), atol=1e-4)
    assert torch.allclose(fft2c(ifft2c(k)), k, atol=1e-4)


@pytest.mark.parametrize("contrast", ["T1", "FLAIR"])
@pytest.mark.parametrize(("acc", "frac"), [(2, 0.16), (4, 0.08)])
def test_masks_count_acquired_lines_only(contrast, acc, frac):
    start, stop = ACQUIRED[contrast]
    mask = case_mask("2022061001", contrast, acc, frac)
    assert int(mask.sum()) == round((stop - start) / acc)
    assert not mask[:start].any() and not mask[stop:].any()
    assert center_width(mask) >= round((stop - start) * frac) - 1
    half = center_width(mask) // 2
    assert mask[128 - half : 128 + half].all()
    assert torch.equal(mask, case_mask("2022061001", contrast, acc, frac))
    assert not torch.equal(mask, case_mask("2022061002", contrast, acc, frac))


def test_maps_recover_thephantom():
    image, maps = phantom()
    kspace = acquire(image, maps)
    combined = combine(ifft2c(kspace), coil_maps(kspace, 24)).abs()
    inside = image > 40
    assert ((combined - image).abs()[inside] / image[inside]).mean() < 0.02


def test_maps_survive_bright_scalp_fat_at_4x():
    """Regression: narrow maps in both directions lost 11% of the T1 signal at 4x."""
    image, maps = phantom(1)
    y, x = torch.meshgrid(torch.arange(256) - 128.0, torch.arange(256) - 128.0, indexing="ij")
    radius = torch.sqrt(y**2 + (x * 1.25) ** 2)
    kspace = acquire(image + 400 * torch.exp(-((radius - 92) ** 2) / 8), maps)
    mask = case_mask("2022061001", "T1", 4, 0.08)
    coils = ifft2c(kspace)
    brain = radius < 70

    def unexplained(m):
        kept = (combine(coils, m).abs() ** 2)[:, brain].sum()
        return float(1 - kept / (coils.abs() ** 2).sum(1)[:, brain].sum())

    width = center_width(mask)
    assert unexplained(recon_maps(kspace * mask, mask)) < 0.02
    assert unexplained(recon_maps(kspace * mask, mask)) < unexplained(
        coil_maps(kspace * mask, width, fe_width=width)
    )


@pytest.mark.parametrize("shift", [(0.36, -1.24), (-3.5, 2.0)])
def test_shift_is_estimated_and_undone(shift):
    image, maps = phantom()
    fixed = acquire(image, maps, noise=1.0)
    moved = shift_kspace(acquire(image, maps), *shift)

    def magnitude(k):
        return combine(ifft2c(k), coil_maps(k, 24)).abs()

    dy, dx = estimate_shift(magnitude(fixed), magnitude(moved))
    assert abs(dy - shift[0]) < 0.06 and abs(dx - shift[1]) < 0.06
    back = magnitude(shift_kspace(moved, -dy, -dx))
    truth = magnitude(acquire(image, maps))
    assert (back - truth).norm() < 0.2 * (magnitude(moved) - truth).norm()


def test_through_plane_sign():
    z = torch.arange(18.0)[:, None, None]
    ramp = torch.arange(32.0)[None, None] / 32

    def volume(d):
        return torch.exp(-((z - 9 - d - 4 * ramp) ** 2) / 8).expand(18, 32, 32)

    assert abs(through_plane_shift(volume(0.0), volume(0.0))) < 0.02
    assert 0.1 < through_plane_shift(volume(0.0), volume(0.25)) < 0.4


def test_wavelet_is_orthonormal():
    filters = _filters("cpu")
    x = torch.randn(2, 1, 64, 64)
    bands = dwt(x, filters)
    assert torch.allclose(idwt(bands, filters), x, atol=1e-5)
    assert torch.isclose(bands.norm(), x.norm(), rtol=1e-5)


def test_compressed_sensing_beats_zero_filled_and_is_deterministic():
    image, maps = phantom(1)
    kspace = acquire(image, maps, noise=1.0)
    mask = case_mask("2022061001", "T1", 4, 0.08)
    truth = combine(ifft2c(acquire(image, maps)), coil_maps(acquire(image, maps), 24)).abs()
    cs = compressed_sensing(kspace, mask, 0.005, iterations=40)
    assert (cs - truth).norm() < 0.7 * (zero_filled(kspace, mask) - truth).norm()
    assert torch.equal(cs, compressed_sensing(kspace, mask, 0.005, iterations=40))


def test_compressed_sensing_does_not_depend_on_where_it_stops():
    image, maps = phantom(1)
    kspace = acquire(image, maps, noise=1.0)
    mask = case_mask("2022061001", "T1", 4, 0.08)
    a, b = (compressed_sensing(kspace, mask, 0.03, iterations=n) for n in (60, 67))
    assert (a - b).norm() < 0.01 * a.norm()


def test_recon_uses_only_sampled_lines():
    image, maps = phantom(1)
    kspace = acquire(image, maps)
    mask = case_mask("2022061001", "T1", 4, 0.08)
    spoiled = torch.where(mask, kspace, torch.full_like(kspace, 1e6))
    assert torch.equal(zero_filled(kspace, mask), zero_filled(spoiled, mask))
    assert torch.equal(recon_maps(kspace * mask, mask), recon_maps(spoiled * mask, mask))


@pytest.mark.parametrize("diameter", [3, 5, 8, 12])
def test_lesion_area_matches_its_diameter(diameter):
    profile = disc_profile((100.3, 90.7), diameter)
    area = float(profile.sum()) * PIXEL_MM**2
    # The soft edge adds pi * edge^2 / 12.
    assert area == pytest.approx(np.pi * diameter**2 / 4 + np.pi / 12, rel=0.02)


def test_lesion_lands_in_place_and_only_in_acquired_columns():
    image, maps = phantom(2)
    kspace = acquire(image, maps)
    profiles = torch.stack([disc_profile((140, 110), 8), torch.zeros(256, 256)])
    lesioned = insert_lesion(kspace, "T1", profiles, torch.tensor([20.0, 0.0]))
    start, stop = ACQUIRED["T1"]
    assert not lesioned[..., :start].any() and not lesioned[..., stop:].any()
    assert torch.equal(lesioned[1], kspace[1])

    recon_map = coil_maps(kspace, 24)
    change = combine(ifft2c(lesioned), recon_map).abs() - combine(ifft2c(kspace), recon_map).abs()
    peak = int(change[0].argmax())
    assert abs(peak // 256 - 140) <= 3 and abs(peak % 256 - 110) <= 3
    assert float(change[0][profiles[0] > 0.99].mean()) == pytest.approx(20, rel=0.1)


def test_recovery_is_one_for_perfect_and_zero_for_erased():
    base = torch.rand(1, 64, 64)
    profile = disc_profile((30, 30), 8, (64, 64))[None]
    lesion = base + 0.3 * profile
    assert lesion_recovery(lesion, base, lesion, base, profile).item() == pytest.approx(1)
    assert lesion_recovery(base, base, lesion, base, profile).item() == 0


def test_ssim_matches_scikit_image():
    ski = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(0)
    a = rng.random((64, 64))
    b = a + 0.1 * rng.random((64, 64))
    ours = ssim_map(torch.from_numpy(b)[None], torch.from_numpy(a)[None], 1.0).mean().item()
    assert ours == pytest.approx(ski.structural_similarity(a, b, data_range=1.0), abs=1e-6)
    head = torch.ones(1, 64, 64, dtype=torch.bool)
    out = slice_metrics(torch.from_numpy(a)[None], torch.from_numpy(a)[None], head, peak=1.0)
    assert out["ssim"].item() == pytest.approx(1) and out["nmse"].item() == 0
