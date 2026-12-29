"""Checkpoints that survive a kill at any moment."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch


def _replace(path: Path, write) -> None:
    """Write beside the target, flush to disk, then swap in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def save_torch(path: Path, state: dict) -> None:
    _replace(path, lambda f: torch.save(state, f))


def save_json(path: Path, value) -> None:
    text = json.dumps(value, indent=1)
    _replace(path, lambda f: f.write(text.encode()))


def load_torch(path: Path, device="cpu") -> dict:
    # weights_only refuses pickled code, which matters for files copied between machines.
    return torch.load(path, map_location=device, weights_only=True)


def find_resume(run_dir: Path, earlier: Path | None) -> Path | None:
    """last.pt of this run, else of the same run inside an earlier session's output."""
    if (run_dir / "last.pt").is_file():
        return run_dir / "last.pt"
    if earlier is None:
        return None
    if not earlier.exists():
        raise FileNotFoundError(f"no earlier output at {earlier}")
    tail = Path(run_dir.parent.name) / run_dir.name / "last.pt"
    hits = [p for p in earlier.rglob("last.pt") if p.parts[-3:] == tail.parts]
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {tail} under {earlier}, found {len(hits)}")
    return hits[0]
