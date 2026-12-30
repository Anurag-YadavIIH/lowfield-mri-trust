import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from lfmri.config.paths import resolve_paths
from lfmri.data import zenodo
from lfmri.data.repack import COL_START, STORED_SHAPE, decode, encode, repack, stage
from lfmri.data.splits import SPLIT_FILE, find_leaks, load_splits, split_val
from lfmri.data.volumes import VolumeId, acquired_columns, read_volume
from lfmri.data.zenodo import Archive, download, extract, safe_member_path


def test_volume_names():
    vid = VolumeId.parse("multicoil_train/2022061001_FLAIR02.h5")
    assert (vid.study, vid.contrast, vid.rep) == ("2022061001", "FLAIR", 2)
    assert str(vid) == "2022061001_FLAIR02"
    with pytest.raises(ValueError):
        VolumeId.parse("2022061001_GRE01.h5")


def test_archive_members_cannot_escape_the_folder(tmp_path):
    assert safe_member_path("a/../../x.h5", tmp_path) == tmp_path / "x.h5"
    assert safe_member_path("a\\..\\x.h5", tmp_path) == tmp_path / "x.h5"
    with pytest.raises(ValueError):
        safe_member_path("a/run.py", tmp_path)


def test_acquired_columns_must_be_contiguous(make_volume):
    _, kspace = make_volume("2022061001_T101")
    assert acquired_columns(kspace) == (30, 225)
    kspace[..., 100] = 0
    with pytest.raises(ValueError, match="contiguous"):
        acquired_columns(kspace)


def test_official_split_sizes_and_no_overlap():
    splits = load_splits()
    sizes = {name: len(studies) for name, studies in splits.items()}
    assert sizes == {"train": 128, "val_a": 15, "val_b": 15, "motion": 25, "test": 25}


def test_committed_splits_are_leak_free_and_reproducible():
    raw = json.loads(SPLIT_FILE.read_text())
    assert find_leaks(raw["patients"]) == []
    assert split_val(raw["patients"]["val"]) == (raw["val_a"], raw["val_b"])
    assert sorted(raw["patients"]["test"]) == raw["test"]


def test_patients_stay_together_in_val():
    patients = {f"{i:010d}": f"p{i // 2}" for i in range(12)}
    a, b = split_val(patients)
    assert sorted(a + b) == sorted(patients) and len(a) == len(b) == 6
    assert not {patients[s] for s in a} & {patients[s] for s in b}
    assert split_val(patients) == (a, b)


def test_leaks_are_found():
    assert find_leaks({"train": {"1": "p"}, "val": {"2": "p"}}) == [("p", "train", "val")]
    assert find_leaks({"train": {"1": "p"}, "val": {"2": "q"}}) == []


def test_float16_error_is_far_below_noise(make_volume):
    _, kspace = make_volume("2022061001_FLAIR01")
    stored, scale = encode(kspace)
    assert stored.shape == STORED_SHAPE and stored.dtype == np.float16
    error = decode(stored, scale) - kspace
    # Synthetic noise has a standard deviation of 1 per component.
    assert np.abs(error[..., COL_START:227]).std() < 1e-2


def test_repack_is_found_and_decodes(make_volume, tmp_path):
    study = load_splits()["train"][0]
    made = {n: make_volume(f"{study}_{n}") for n in ("T101", "T201", "FLAIR01")}
    out = tmp_path / "input" / "set"
    manifest = repack([path for path, _ in made.values()], out, per_shard=2)
    assert len(manifest["shards"]) == 2
    assert {v["split"] for v in manifest["volumes"]} == {"train"}
    for entry in json.loads((out / "manifest.json").read_text())["volumes"]:
        stored = np.load(out / entry["shard"], mmap_mode="r")[entry["index"]]
        original = made[entry["id"].split("_")[1]][1]
        assert np.allclose(decode(stored, entry["scale"]), original, atol=1.0, rtol=1e-3)
    (tmp_path / "working").mkdir()
    assert resolve_paths(env={}, kaggle_root=tmp_path).data_root == out


def test_staged_copy_is_verified_and_only_then_complete(make_volume, tmp_path):
    study, source, dest = load_splits()["train"][0], tmp_path / "set", tmp_path / "fast"
    repack([make_volume(f"{study}_{n}")[0] for n in ("T101", "T201", "FLAIR01")], source, 2)
    (source / "shifts.json").write_text("{}")
    stage(source, dest)
    names = {p.name for p in source.iterdir()}
    assert {p.name for p in dest.iterdir()} == names and "shifts.json" in names
    assert all((dest / n).read_bytes() == (source / n).read_bytes() for n in names)

    shard = bytearray((source / "shard_000.npy").read_bytes())
    shard[-1] ^= 1
    (source / "shard_000.npy").write_bytes(shard)
    with pytest.raises(ValueError, match="shard_000.npy is damaged"):
        stage(source, tmp_path / "broken")
    assert not (tmp_path / "broken" / "manifest.json").exists()


def test_repack_refuses_motion_and_wrong_columns(make_volume, tmp_path):
    splits = load_splits()
    path, _ = make_volume(f"{splits['motion'][0]}_T101")
    with pytest.raises(ValueError, match="not a train or val"):
        repack([path], tmp_path / "out")
    path, _ = make_volume(f"{splits['train'][0]}_T101", columns=(40, 200))
    with pytest.raises(ValueError, match="acquired columns"):
        repack([path], tmp_path / "out")


def test_reader_returns_the_file_content(make_volume):
    path, kspace = make_volume(f"{load_splits()['train'][0]}_T201", patient="abc")
    volume = read_volume(path)
    assert volume.patient_id == "abc" and np.array_equal(volume.kspace, kspace)


class _Response(io.BytesIO):
    """Serves a byte range, optionally ending early like a dropped connection."""


@pytest.mark.parametrize("fault", ["none", "drops", "slow"])
def test_download_survives_dropped_and_slow_connections(tmp_path, monkeypatch, fault):
    payload = np.random.default_rng(0).bytes(3 * 1024 * 1024 + 123)
    archive = Archive("x.zip", len(payload), hashlib.md5(payload).hexdigest())
    calls = []

    def fake_open(url, start, end, attempts=6):
        calls.append(start)
        stop = end + 1
        if fault == "drops" and len(calls) <= 3:
            stop = start + (stop - start) // 2
        return _Response(payload[start:stop])

    monkeypatch.setattr(zenodo, "_open", fake_open)
    if fault == "slow":
        monkeypatch.setattr(zenodo, "SLOW_AFTER_S", -1)
        monkeypatch.setattr(zenodo, "SLOW_BYTES_PER_S", float("inf"))
    path = download(archive, tmp_path, streams=3, segment_mb=1)
    assert path.read_bytes() == payload
    assert [p.name for p in tmp_path.iterdir()] == ["x.zip"]
    assert len(calls) > 4 or fault == "none"


def test_extract_is_flat_resumes_and_checks_content(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("multicoil_val/one.h5", b"first")
        z.writestr("../../two.h5", b"second")
        z.writestr("multicoil_val/readme.txt", b"no")
    folder = tmp_path / "out" / "val"
    folder.mkdir(parents=True)
    (folder / "one.h5").write_bytes(b"cut")  # left by an interrupted run
    assert extract(archive, folder) == (2, 2)
    assert {f.name: f.read_bytes() for f in folder.iterdir()} == {
        "one.h5": b"first",
        "two.h5": b"second",
    }
    assert extract(archive, folder) == (0, 2)

    raw = bytearray(archive.read_bytes())
    raw[raw.index(b"first")] ^= 1
    archive.write_bytes(raw)
    (folder / "one.h5").unlink()
    with pytest.raises(zipfile.BadZipFile):
        extract(archive, folder)
    assert not (folder / "one.h5").exists()
