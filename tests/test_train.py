import numpy as np
import pytest
import torch

from lfmri.config.schema import ExperimentConfig, MaskConfig
from lfmri.data.cases import load_case
from lfmri.data.repack import repack
from lfmri.data.shards import Batch, Shards, StepSampler, TrainSlices, write_shifts
from lfmri.data.splits import load_splits
from lfmri.train import train
from lfmri.train.checkpoint import find_resume, load_torch
from lfmri.train.loop import learning_rate

SPLITS = load_splits()
STUDY, VAL = SPLITS["train"][0], SPLITS["val_a"][0]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """A tiny repacked dataset: two contrasts for training, one for validation."""
    import h5py

    from lfmri.data.volumes import ACQUIRED, SHAPE

    from .phantom import acquire, phantom

    folder = tmp_path_factory.mktemp("h5")
    image, maps = phantom(1)
    names = [f"{STUDY}_T1{r:02d}" for r in (1, 2, 3)] + [f"{STUDY}_FLAIR{r:02d}" for r in (1, 2)]
    names += [f"{VAL}_T1{r:02d}" for r in (1, 2, 3)]
    for i, name in enumerate(names):
        contrast = "FLAIR" if "FLAIR" in name else "T1"
        start, stop = ACQUIRED[contrast]
        clean = acquire(image, maps, contrast).numpy()[0]
        rng = np.random.default_rng(i)
        noise = rng.normal(size=(*SHAPE, 2)).astype(np.float32)
        kspace = (clean + noise[..., 0] + 1j * noise[..., 1]).astype(np.complex64)
        kspace *= np.exp(0.05j * i * (np.arange(256) - 128) / 40).astype(np.complex64)
        kspace[..., :start] = 0
        kspace[..., stop:] = 0
        with h5py.File(folder / f"{name}.h5", "w") as f:
            f["kspace"] = kspace
            f.attrs["patient_id"] = name[:10]
    out = tmp_path_factory.mktemp("shards")
    repack(sorted(folder.glob("*.h5")), out, per_shard=3)
    write_shifts(out)
    return folder, out


@pytest.fixture
def few_slices(monkeypatch):
    """Train on 12 of the 90 slices, so that whole runs take seconds."""

    class Few(TrainSlices):
        def __init__(self, *args):
            super().__init__(*args)
            self.items = self.items[::8]

    monkeypatch.setattr("lfmri.train.loop.TrainSlices", Few)


def config(**train_settings):
    settings = {"epochs": 2, "batch_size": 4, "amp": False, "workers": 0} | train_settings
    return ExperimentConfig(
        name="tiny",
        model={"kind": "unet", "channels": 4, "pools": 1},
        train=settings,
    )


def test_every_repetition_is_an_input_and_val_is_never_used(data):
    dataset = TrainSlices(Shards(data[1]), MaskConfig(), seed=0)
    assert len(dataset) == 5 * 18
    assert {key[0] for key, _, _ in dataset.items} == {STUDY}


def test_training_target_equals_the_evaluation_reference(data):
    """Training and evaluation must agree on what the right answer is."""
    folder, out = data
    dataset = TrainSlices(Shards(out), MaskConfig(), seed=0)
    for contrast in ("T1", "FLAIR"):
        index = dataset.items.index(((STUDY, contrast), 0, 9))
        batch = Batch.build(torch.utils.data.default_collate([dataset[0, index]]), "cpu")
        case = load_case(sorted(folder.glob(f"{STUDY}_{contrast}*.h5")))
        expected = case.reference()[9]
        # The noise has standard deviation 1. Maps are undefined in the empty
        # background, where 16-bit rounding changes them, so compare the object.
        inside = expected > 20
        assert inside.sum() > 10_000
        assert (batch.target[0] * batch.scale[0] - expected)[inside].abs().max() < 0.05
        assert torch.allclose(
            batch.kspace[0] * batch.scale[0],
            case.kspace[9] * batch.mask[0],
            atol=1e-3 * float(case.kspace[9].abs().max()),
        )


def test_masks_depend_only_on_seed_epoch_and_index(data):
    a = TrainSlices(Shards(data[1]), MaskConfig(), seed=0)
    b = TrainSlices(Shards(data[1]), MaskConfig(), seed=1)
    assert torch.equal(a[0, 7]["mask"], a[0, 7]["mask"])
    assert not torch.equal(a[0, 7]["mask"], a[1, 7]["mask"])
    assert not torch.equal(a[0, 7]["mask"], b[0, 7]["mask"])
    for contrast, lines in (("T1", 195), ("FLAIR", 198)):
        used = {int(a[0, i]["mask"].sum()) for i, x in enumerate(a.items) if x[0][1] == contrast}
        assert used == {round(lines / 2), round(lines / 4)}


def test_sampler_covers_each_epoch_once_and_restarts_anywhere():
    full = list(StepSampler(20, 4, seed=3, start=0, stop=15))
    for epoch in range(3):
        seen = [i for batch in full[5 * epoch : 5 * epoch + 5] for e, i in batch if e == epoch]
        assert sorted(seen) == list(range(20))
    assert full[:5] != full[5:10]
    assert list(StepSampler(20, 4, seed=3, start=7, stop=15)) == full[7:]


def test_interrupted_run_equals_an_uninterrupted_one(data, few_slices, tmp_path):
    kwargs = {"device": "cpu", "log": lambda text: None}
    whole = train(config(), data[1], tmp_path / "a" / "seed0", **kwargs)
    # Stop inside the first epoch, then continue from the output of that session.
    first = train(config(), data[1], tmp_path / "s1" / "tiny" / "seed0", stop_after=2, **kwargs)
    assert not first.finished and first.history == []
    second = train(
        config(), data[1], tmp_path / "s2" / "tiny" / "seed0", resume_from=tmp_path / "s1", **kwargs
    )
    assert whole.finished and second.finished and whole.step == second.step == 6
    one = load_torch(tmp_path / "a" / "seed0" / "last.pt")
    two = load_torch(tmp_path / "s2" / "tiny" / "seed0" / "last.pt")
    for name, value in one["model"].items():
        assert torch.equal(value, two["model"][name]), name
    timing = ("slices_per_s", "data_wait", "val_s")
    for x, y in zip(whole.history, second.history, strict=True):
        assert {k: v for k, v in x.items() if k not in timing} == {
            k: v for k, v in y.items() if k not in timing
        }
    assert not list(tmp_path.rglob("*.tmp"))


def test_resume_refuses_another_experiment(data, few_slices, tmp_path):
    kwargs = {"device": "cpu", "log": lambda text: None, "stop_after": 1}
    train(config(), data[1], tmp_path / "tiny" / "seed0", **kwargs)
    with pytest.raises(ValueError, match="another experiment"):
        train(config(lr=0.5), data[1], tmp_path / "tiny" / "seed0", **kwargs)


def test_time_guard_stops_and_leaves_a_usable_checkpoint(data, few_slices, tmp_path):
    import time

    run_dir = tmp_path / "tiny" / "seed0"
    result = train(
        config(),
        data[1],
        run_dir,
        device="cpu",
        started=time.monotonic() - 8 * 3600,
        log=lambda text: None,
    )
    assert not result.finished and result.step == 1
    assert load_torch(run_dir / "last.pt")["step"] == 1


def test_missing_or_ambiguous_earlier_output_is_an_error(tmp_path):
    run_dir = tmp_path / "now" / "unet" / "seed0"
    assert find_resume(run_dir, None) is None
    with pytest.raises(FileNotFoundError):
        find_resume(run_dir, tmp_path / "nowhere")
    (tmp_path / "old").mkdir()
    with pytest.raises(FileNotFoundError):
        find_resume(run_dir, tmp_path / "old")


def test_learning_rate_warms_up_then_decays():
    rates = [learning_rate(s, 10_000, 1e-3) for s in range(10_000)]
    assert rates[0] < 1e-5 and max(rates) == pytest.approx(1e-3) and rates.index(max(rates)) < 501
    assert rates[-1] == pytest.approx(1e-5, rel=0.01)
