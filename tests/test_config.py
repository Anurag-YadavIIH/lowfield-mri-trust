import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from lfmri.config import PathsError, load_config, resolve_paths
from lfmri.config.paths import DATA_ENV, MANIFEST, MANIFEST_KIND, OUT_ENV

REPO = Path(__file__).resolve().parents[1]


def _kaggle(tmp_path, *mounts, kind=MANIFEST_KIND):
    root = tmp_path / "kaggle"
    (root / "working").mkdir(parents=True)
    (root / "input").mkdir()
    for mount in mounts:
        folder = root / "input" / mount
        folder.mkdir(parents=True)
        (folder / MANIFEST).write_text(json.dumps({"kind": kind}))
    return root


@pytest.mark.parametrize("mount", ["m4raw", "datasets/someone/m4raw"])
def test_kaggle_data_is_found_wherever_it_is_mounted(tmp_path, mount):
    root = _kaggle(tmp_path, mount)
    paths = resolve_paths(env={}, kaggle_root=root)
    assert paths.data_root == root / "input" / mount
    assert paths.out_root == root / "working"


def test_kaggle_ignores_foreign_manifests_and_rejects_ambiguity(tmp_path):
    with pytest.raises(PathsError, match="no data root"):
        resolve_paths(env={}, kaggle_root=_kaggle(tmp_path / "a", "other", kind="else"))
    with pytest.raises(PathsError, match="several datasets"):
        resolve_paths(env={}, kaggle_root=_kaggle(tmp_path / "b", "one", "two"))


def test_order_is_argument_then_env_then_file(tmp_path):
    for name in ("arg", "env", "file"):
        (tmp_path / name).mkdir()
    (tmp_path / "paths.local.yaml").write_text(
        f"data_root: {(tmp_path / 'file').as_posix()}\nout_root: {(tmp_path / 'out').as_posix()}\n"
    )
    env = {DATA_ENV: str(tmp_path / "env")}
    kw = {"repo_root": tmp_path, "kaggle_root": tmp_path / "none"}
    assert resolve_paths(tmp_path / "arg", env=env, **kw).data_root.name == "arg"
    assert resolve_paths(env=env, **kw).data_root.name == "env"
    assert resolve_paths(env={}, **kw).data_root.name == "file"
    # The output root is resolved on its own.
    assert resolve_paths(env=env, **kw).out_source == "paths.local.yaml"


def test_missing_folder_is_an_error(tmp_path):
    env = {DATA_ENV: str(tmp_path / "gone"), OUT_ENV: str(tmp_path)}
    with pytest.raises(PathsError, match="does not exist"):
        resolve_paths(env=env, kaggle_root=tmp_path / "none")


@pytest.mark.parametrize("name", ["unet", "unrolled"])
def test_shipped_configs_load_and_hash_stably(name):
    path = REPO / "configs" / f"{name}.yaml"
    config = load_config(path)
    assert config.model.kind == name
    assert config.digest() == load_config(path).digest()
    assert config.digest() != load_config(path, seed=1).digest()


def test_configs_hold_no_paths():
    for path in (REPO / "configs").glob("*.yaml"):
        text = path.read_text()
        assert "kaggle" not in text and ":/" not in text and ":\\" not in text


def test_typos_and_impossible_masks_are_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\nmodel: {kind: unet, chanels: 8}\n")
    with pytest.raises(ValidationError):
        load_config(bad)
    bad.write_text(
        "name: x\nmodel: {kind: unet}\nmasks: {accelerations: [4], center_fractions: [0.3]}\n"
    )
    with pytest.raises(ValidationError):
        load_config(bad)
