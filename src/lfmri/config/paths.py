"""Where data and outputs live on this machine.

Paths are kept out of experiment configs, so the same experiment file (and hash)
works on the laptop and on Kaggle. Each root is resolved separately, in order:

1. explicit argument (command line)
2. LFMRI_DATA_ROOT / LFMRI_OUT_ROOT
3. paths.local.yaml in the repo (git-ignored)
4. Kaggle: the folder under /kaggle/input that holds our manifest.json
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

DATA_ENV = "LFMRI_DATA_ROOT"
OUT_ENV = "LFMRI_OUT_ROOT"
LOCAL_FILE = "paths.local.yaml"
MANIFEST = "manifest.json"
MANIFEST_KIND = "lfmri-repacked"


class PathsError(RuntimeError):
    pass


@dataclass(frozen=True)
class Paths:
    data_root: Path
    out_root: Path
    data_source: str
    out_source: str


def find_kaggle_data(kaggle_input: Path, max_depth: int = 5) -> Path | None:
    """Find our dataset by its manifest, so a changed mount path does not matter."""
    hits: list[Path] = []
    level = [kaggle_input]
    for _ in range(max_depth + 1):
        deeper: list[Path] = []
        for folder in level:
            candidate = folder / MANIFEST
            if candidate.is_file():
                try:
                    kind = json.loads(candidate.read_text(encoding="utf-8")).get("kind")
                except (ValueError, AttributeError):
                    kind = None
                if kind == MANIFEST_KIND:
                    hits.append(folder)
                    continue
            deeper += [p for p in folder.iterdir() if p.is_dir()]
        level = deeper
    if len(hits) > 1:
        listed = ", ".join(str(h) for h in sorted(hits))
        raise PathsError(f"several datasets found ({listed}); set {DATA_ENV}")
    return hits[0] if hits else None


def _read_local(repo_root: Path | None) -> dict:
    if repo_root is None or not (repo_root / LOCAL_FILE).is_file():
        return {}
    loaded = yaml.safe_load((repo_root / LOCAL_FILE).read_text(encoding="utf-8")) or {}
    unknown = set(loaded) - {"data_root", "out_root"}
    if unknown:
        raise PathsError(f"unknown keys in {LOCAL_FILE}: {sorted(unknown)}")
    return loaded


def resolve_paths(
    data_root: str | Path | None = None,
    out_root: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    repo_root: Path | None = None,
    kaggle_root: Path = Path("/kaggle"),
) -> Paths:
    env = os.environ if env is None else env
    local = _read_local(repo_root)

    def pick(argument, variable, key):
        if argument:
            return Path(argument), "argument"
        if env.get(variable):
            return Path(env[variable]), variable
        if local.get(key):
            return Path(local[key]), LOCAL_FILE
        return None, ""

    data, data_source = pick(data_root, DATA_ENV, "data_root")
    out, out_source = pick(out_root, OUT_ENV, "out_root")

    if data is None and (kaggle_root / "input").is_dir():
        data, data_source = find_kaggle_data(kaggle_root / "input"), "kaggle"
    if out is None and (kaggle_root / "working").is_dir():
        out, out_source = kaggle_root / "working", "kaggle"

    if data is None:
        raise PathsError(f"no data root: set {DATA_ENV} or data_root in {LOCAL_FILE}")
    if out is None:
        raise PathsError(f"no output root: set {OUT_ENV} or out_root in {LOCAL_FILE}")
    if not data.is_dir():
        raise PathsError(f"data root from {data_source} does not exist: {data}")
    return Paths(data, out, data_source, out_source)
