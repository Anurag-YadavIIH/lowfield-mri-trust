import hashlib
import json
import subprocess

import pytest

from lfmri.data.lock import CONFIRM, PROTOCOL_TAG, TestSetLocked, UnlockToken, guard, unlock
from lfmri.data.repack import repack
from lfmri.data.splits import load_splits
from lfmri.data.volumes import read_volume


def _git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run(["git", "-C", str(repo), *identity, *args], check=True, capture_output=True)


@pytest.fixture
def ready(tmp_path):
    """A repo that meets every unlock condition."""
    repo, runs = tmp_path / "repo", tmp_path / "runs"
    (repo / "locks").mkdir(parents=True)
    runs.mkdir()
    (runs / "a.pt").write_bytes(b"weights")
    (repo / "protocol.md").write_text("fixed\n")
    digest = hashlib.sha256(b"weights").hexdigest()
    (repo / "locks" / "checkpoints.json").write_text(json.dumps({"a.pt": digest}))
    _git(repo, "init")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "x")
    _git(repo, "tag", PROTOCOL_TAG)
    return repo, runs


def test_test_volumes_are_locked_by_study_and_by_folder(make_volume):
    study = load_splits()["test"][0]
    path, _ = make_volume(f"{study}_T101")
    with pytest.raises(TestSetLocked):
        read_volume(path)
    with pytest.raises(TestSetLocked):
        repack([path], path.parent / "out")
    renamed, _ = make_volume("2022061001_T101", folder="multicoil_test")
    with pytest.raises(TestSetLocked):
        read_volume(renamed)
    with pytest.raises(TestSetLocked):
        guard(study, path, "not a token")


def test_unlock_works_once_ready_and_is_logged(ready, make_volume):
    repo, runs = ready
    token = unlock(repo, runs, CONFIRM, "final evaluation")
    log = (repo / "locks" / "unlock_log.jsonl").read_text().splitlines()
    assert len(log) == 1 and json.loads(log[0])["commit"] == token.commit
    path, _ = make_volume(f"{load_splits()['test'][0]}_T101")
    assert isinstance(token, UnlockToken) and read_volume(path, token).id.rep == 1


def test_unlock_needs_phrase_and_reason(ready):
    repo, runs = ready
    with pytest.raises(TestSetLocked, match="phrase"):
        unlock(repo, runs, "yes", "r")
    with pytest.raises(TestSetLocked, match="reason"):
        unlock(repo, runs, CONFIRM, " ")


def test_unlock_refuses_uncommitted_changes(ready):
    repo, runs = ready
    (repo / "extra.txt").write_text("x")
    with pytest.raises(TestSetLocked, match="commit all changes"):
        unlock(repo, runs, CONFIRM, "r")


def test_unlock_refuses_a_protocol_edited_after_the_tag(ready):
    repo, runs = ready
    (repo / "protocol.md").write_text("moved goalposts\n")
    _git(repo, "commit", "-am", "edit")
    with pytest.raises(TestSetLocked, match="protocol.md changed"):
        unlock(repo, runs, CONFIRM, "r")


def test_unlock_refuses_without_tag_or_with_changed_weights(ready):
    repo, runs = ready
    (runs / "a.pt").write_bytes(b"other")
    with pytest.raises(TestSetLocked, match="does not match"):
        unlock(repo, runs, CONFIRM, "r")
    _git(repo, "tag", "-d", PROTOCOL_TAG)
    with pytest.raises(TestSetLocked, match="git merge-base failed"):
        unlock(repo, runs, CONFIRM, "r")
