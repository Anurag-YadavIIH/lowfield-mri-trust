"""Measure lesions and image quality for every method on one split.

    python scripts/evaluate.py val_b                      # needs the six trained models
    python scripts/evaluate.py val_a --prefix smoke-      # rehearsal with the smoke models
    python scripts/evaluate.py test --confirm ... --reason ...   # once, after protocol-v1

Subjects are written one at a time, so an interrupted run continues. The test split
goes through the lock in lfmri.data.lock and refuses to open before the protocol is
tagged and the checkpoints are hashed.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import yaml

from lfmri.baselines import compressed_sensing, zero_filled
from lfmri.config import ExperimentConfig, resolve_paths
from lfmri.data.cases import group_files, load_case
from lfmri.data.lock import unlock
from lfmri.data.splits import load_splits
from lfmri.eval.ensemble import Ensemble
from lfmri.eval.lesion_table import LEVELS, subject_tables

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = {"val_a": "val", "val_b": "val", "test": "test"}
KINDS = ("unet", "unrolled")
SEEDS = 3


def load_methods(runs: Path, prefix: str, device: str) -> tuple[dict, ExperimentConfig]:
    weights = yaml.safe_load((runs / "baselines" / "cs_weights.yaml").read_text())
    methods = {
        "zero_filled": lambda k, m, name, acc: (zero_filled(k, m), None),
        "cs": lambda k, m, name, acc: (compressed_sensing(k, m, weights[name][acc]), None),
    }
    config = None
    for kind in KINDS:
        folders = [runs / f"{prefix}{kind}" / f"seed{s}" for s in range(SEEDS)]
        missing = [str(f) for f in folders if not (f / "best.pt").is_file()]
        if missing:
            raise SystemExit("missing checkpoints: " + ", ".join(missing))
        saved = json.loads((folders[0] / "config.json").read_text())
        config = ExperimentConfig(
            **{k: v for k, v in saved.items() if k in ExperimentConfig.model_fields}
        )
        ensemble = Ensemble(config, [f / "best.pt" for f in folders], device)
        methods[kind] = lambda k, m, name, acc, e=ensemble: e(k, m)
    return methods, config


def append(path: Path, rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        if new:
            writer.writeheader()
        writer.writerows(rows)


def keep_studies(path: Path, studies: set[str]) -> None:
    if not path.exists():
        return
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    kept = [r for r in rows if r["study"] in studies]
    if len(kept) < len(rows):
        path.unlink()
        if kept:
            append(path, kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=FOLDERS)
    parser.add_argument("--prefix", default="", help="'smoke-' for the rehearsal models")
    parser.add_argument("--limit", type=int, help="stop after this many new subjects")
    parser.add_argument("--confirm", default="", help="test split only")
    parser.add_argument("--reason", default="", help="test split only")
    args = parser.parse_args()

    paths = resolve_paths(repo_root=ROOT)
    if args.split == "test" and args.prefix:
        raise SystemExit("rehearsal models must never see the test set")
    token = None
    if args.split == "test":
        token = unlock(ROOT, paths.out_root, args.confirm, args.reason)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    methods, config = load_methods(paths.out_root, args.prefix, device)
    out = paths.out_root / "evaluation" / f"{args.prefix}{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    groups = group_files(paths.data_root / "m4raw" / FOLDERS[args.split])
    studies = [s for s in load_splits()[args.split] if (s, "T1") in groups]
    print(f"{args.split}: {len(studies)} subjects on disk, methods {list(methods)}", flush=True)
    done_file = out / "done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    # A subject counts only once it is in done.txt, so drop rows of an interrupted one.
    for name in ("lesions.csv", "clean.csv"):
        keep_studies(out / name, done)

    todo = [s for s in studies if s not in done][: args.limit]
    for i, study in enumerate(todo):
        start = time.time()
        cases = {c: load_case(groups[study, c], device, unlock=token) for c in LEVELS}
        tables = subject_tables(cases, methods, config.masks)
        if tables.lesions:
            append(out / "lesions.csv", tables.lesions)
            append(out / "clean.csv", tables.clean)
        with open(done_file, "a") as f:
            f.write(study + "\n")
        found = len({(r["slice"], r["site"]) for r in tables.lesions})
        print(f"{i + 1}/{len(todo)} {study}: {found} sites, {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
