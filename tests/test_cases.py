import h5py
import numpy as np
import pytest
import torch

from lfmri.data.cases import average, group_files, load_case
from lfmri.data.lock import TestSetLocked
from lfmri.data.splits import load_splits
from lfmri.data.volumes import SHAPE
from lfmri.lesions import choose_sites, head_mask
from lfmri.physics import shift_kspace

from .phantom import acquire, phantom

TRAIN = load_splits()["train"][0]


@pytest.fixture(scope="module")
def clean():
    image, maps = phantom(SHAPE[0])
    return acquire(image, maps)


def _write(folder, name, kspace):
    folder.mkdir(exist_ok=True)
    with h5py.File(folder / f"{name}.h5", "w") as f:
        f["kspace"] = kspace.numpy().astype(np.complex64)
        f.attrs["patient_id"] = "p"


def _noisy(kspace, seed, level=1.0):
    g = torch.Generator().manual_seed(seed)
    noise = torch.view_as_complex(torch.randn(*kspace.shape, 2, generator=g))
    return torch.where(kspace != 0, kspace + level * noise, 0)


def test_reference_leaves_out_the_input_and_undoes_shifts(clean, tmp_path):
    _write(tmp_path, f"{TRAIN}_T101", _noisy(clean, 1))
    _write(tmp_path, f"{TRAIN}_T102", _noisy(shift_kspace(clean, 0.8, -1.4), 2))
    _write(tmp_path, f"{TRAIN}_T103", _noisy(shift_kspace(clean, -0.5, 0.6), 3))
    files = group_files(tmp_path)[TRAIN, "T1"]
    assert [f.stem[-2:] for f in files] == ["01", "02", "03"]

    case = load_case(files)
    assert len(case.references) == 2
    assert case.shifts[0][:2] == pytest.approx((0.8, -1.4), abs=0.06)
    assert case.shifts[1][:2] == pytest.approx((-0.5, 0.6), abs=0.06)

    # Compare the error beyond the noise floor, which two unshifted scans define.
    truth = average([clean])
    floor = (average([_noisy(clean, 2), _noisy(clean, 3)]) - truth).norm() ** 2
    aligned = (case.reference() - truth).norm() ** 2 - floor
    unaligned = (load_case(files, align=False).reference() - truth).norm() ** 2 - floor
    assert unaligned > 0.5 * floor
    assert abs(aligned) < 0.05 * unaligned

    # Changing the input must not change what the reference is made of.
    assert torch.allclose(case.kspace, _noisy(clean, 1))
    assert all(not torch.allclose(k, case.kspace) for k in case.references)
    assert len(load_case(files, max_references=1).references) == 1


def test_complex_average_lowers_the_noise_floor(clean):
    scans = [_noisy(clean, s) for s in range(4)]
    air = ~torch.from_numpy(head_mask(average([clean]).numpy()))
    one, four = average(scans[:1])[air].mean(), average(scans)[air].mean()
    assert four < 0.7 * one


def test_loading_a_test_subject_is_refused(clean, tmp_path):
    study = load_splits()["test"][0]
    for rep in (1, 2):
        _write(tmp_path, f"{study}_T10{rep}", clean)
    with pytest.raises(TestSetLocked):
        load_case(group_files(tmp_path)[study, "T1"])


def test_sites_land_in_white_matter_and_apart(clean):
    t1 = average([clean]).numpy()
    y, x = np.mgrid[:256, :256] - 128.0
    # Two regions that are dark on T2, as white matter is.
    white = np.hypot(y, x - 32) < 18
    white |= np.hypot(y, x + 32) < 18
    refs = {"T1": t1, "T2": np.where(white, 0.5, 1.0) * t1, "FLAIR": t1}
    sites = choose_sites(refs, [8, 9], per_slice=2)
    assert sites == choose_sites(refs, [8, 9], per_slice=2)
    for points in sites.values():
        assert len(points) == 2
        assert all(white[p] for p in points)
        (a, b), (c, d) = points
        assert np.hypot(a - c, b - d) * 240 / 256 >= 30
