"""The test lock.

Test volumes cannot be read until the protocol is tagged in git and the final
checkpoints are hashed. Each unlock is appended to a log that is committed.
This guards against accidents and records intent; it is not a security boundary.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

PROTOCOL_TAG = "protocol-v1"
CONFIRM = "unlock-test-once"
_TEST_FOLDER = "multicoil_test"
_SPLIT_FILE = Path(__file__).with_name("splits.json")


class TestSetLocked(RuntimeError):
    __test__ = False  # not a pytest class


@dataclass(frozen=True)
class UnlockToken:
    """Proof that `unlock` ran. Only `unlock` should create one."""

    commit: str
    time: str


@lru_cache(maxsize=1)
def test_studies() -> frozenset[str]:
    return frozenset(json.loads(_SPLIT_FILE.read_text(encoding="utf-8"))["test"])


def guard(study: str, path: str | Path, token: UnlockToken | None) -> None:
    is_test = study in test_studies() or _TEST_FOLDER in str(path)
    if is_test and not isinstance(token, UnlockToken):
        raise TestSetLocked(f"{study} is a test subject and the test set is locked")


def _git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if done.returncode != 0:
        raise TestSetLocked(f"git {args[0]} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def unlock(repo: Path, checkpoint_dir: Path, confirm: str, reason: str) -> UnlockToken:
    """Check every condition, log the unlock, then return a token for reading test data.

    locks/checkpoints.json maps checkpoint file names to SHA-256 hashes.
    """
    if confirm != CONFIRM:
        raise TestSetLocked("confirmation phrase missing")
    if not reason.strip():
        raise TestSetLocked("a reason is required")
    if _git(repo, "status", "--porcelain"):
        raise TestSetLocked("commit all changes before unlocking")

    _git(repo, "merge-base", "--is-ancestor", PROTOCOL_TAG, "HEAD")
    tagged = _git(repo, "rev-parse", f"{PROTOCOL_TAG}:protocol.md")
    current = _git(repo, "rev-parse", "HEAD:protocol.md")
    if tagged != current:
        raise TestSetLocked(f"protocol.md changed after {PROTOCOL_TAG}")

    hashes_file = repo / "locks" / "checkpoints.json"
    hashes = json.loads(hashes_file.read_text(encoding="utf-8")) if hashes_file.is_file() else {}
    if not hashes:
        raise TestSetLocked("no hashed checkpoints in locks/checkpoints.json")
    for name, expected in hashes.items():
        path = checkpoint_dir / name
        if not path.is_file() or _sha256(path) != expected:
            raise TestSetLocked(f"checkpoint {name} is missing or does not match its hash")

    token = UnlockToken(_git(repo, "rev-parse", "HEAD"), datetime.now(UTC).isoformat())
    entry = {"time": token.time, "commit": token.commit, "reason": reason.strip()}
    with open(repo / "locks" / "unlock_log.jsonl", "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry) + "\n")
    return token
