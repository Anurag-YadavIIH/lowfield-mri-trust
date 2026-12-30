"""Assemble the demo: models, preset scans and app, in one folder. Uploads nothing.

    python scripts/make_space.py                    # final models, Val-B thresholds
    python scripts/make_space.py --prefix smoke-    # rehearsal models, marked as such

Writes app/bundle for local use and <out>/space ready for a Hugging Face Docker Space.
Preset scans come from Val-A subjects, never from the test set.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml

from lfmri.config import resolve_paths
from lfmri.config.schema import ExperimentConfig
from lfmri.data.cases import average, group_files, load_case
from lfmri.data.repack import encode
from lfmri.data.splits import load_splits
from lfmri.data.volumes import read_volume
from lfmri.eval.analysis import Table, fit_thresholds
from lfmri.eval.lesion_table import LEVELS, SLICES, SSIM_REFERENCES
from lfmri.lesions import choose_sites, head_mask
from lfmri.train.checkpoint import load_torch

ROOT = Path(__file__).resolve().parents[1]
KINDS, SEEDS, SUBJECTS = ("unet", "unrolled"), 3, 3
SPACE_README = """---
title: Can you trust this scan?
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
license: cc-by-4.0
---

Research demo for [lowfield-mri-trust](https://github.com/Anurag-YadavIIH/lowfield-mri-trust).
Not for medical use. Scans: M4Raw (doi:10.5281/zenodo.8056074), CC BY 4.0, repacked.
The code is under the MIT licence. Lesions are simulated.
"""


def preset_cases(folder: Path) -> tuple[dict, dict]:
    """One slice per contrast from the first Val-A subjects."""
    groups = group_files(folder)
    studies = [s for s in load_splits()["val_a"] if (s, "T1") in groups][:SUBJECTS]
    about, arrays = {}, {}
    for number, study in enumerate(studies, 1):
        cases = {c: load_case(groups[study, c]) for c in LEVELS}
        references = {c: case.reference().numpy() for c, case in cases.items()}
        sites = choose_sites(references, list(SLICES))
        s = next(s for s in reversed(SLICES) if sites[s])
        for contrast, case in cases.items():
            key = f"{number}-{contrast.lower()}"
            stored = [encode(read_volume(f).kspace[s]) for f in groups[study, contrast]]
            for i, (array, _) in enumerate(stored):
                arrays[f"{key}/{i}"] = array
            arrays[f"{key}/head"] = np.packbits(head_mask(references[contrast])[s])
            few = case.references[: SSIM_REFERENCES[contrast]]
            about[key] = {
                "label": f"Volunteer {number}, {contrast}",
                "study": study,
                "contrast": contrast,
                "slice": s,
                "center": [int(v) for v in sites[s][0]],
                "scales": [scale for _, scale in stored],
                "shifts": [list(shift[:2]) for shift in case.shifts],
                "peak": float(average(few).max()),
            }
    return about, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", default="", help="'smoke-' for the rehearsal models")
    args = parser.parse_args()
    paths = resolve_paths(repo_root=ROOT)
    runs, bundle = paths.out_root, ROOT / "app" / "bundle"

    if args.prefix:
        clean = Table.read(runs / "evaluation" / f"{args.prefix}val_a" / "clean.csv")
        thresholds = fit_thresholds(clean)
    else:
        thresholds = json.loads((ROOT / "locks" / "thresholds.json").read_text(encoding="utf-8"))

    shutil.rmtree(bundle, ignore_errors=True)
    (bundle / "models").mkdir(parents=True)
    configs = {}
    for kind in KINDS:
        for seed in range(SEEDS):
            folder = runs / f"{args.prefix}{kind}" / f"seed{seed}"
            weights = load_torch(folder / "best.pt")["model"]
            torch.save({"model": weights}, bundle / "models" / f"{kind}-seed{seed}.pt")
        saved = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        configs[kind] = {k: v for k, v in saved.items() if k in ExperimentConfig.model_fields}

    cases, arrays = preset_cases(paths.data_root / "m4raw" / "val")
    np.savez_compressed(bundle / "cases.npz", **arrays)
    cs = yaml.safe_load((runs / "baselines" / "cs_weights.yaml").read_text())
    info = {
        "rehearsal": bool(args.prefix),
        "source": "M4Raw, doi:10.5281/zenodo.8056074, CC BY 4.0, repacked",
        "configs": configs,
        "cs_weights": {c: {str(a): w for a, w in v.items()} for c, v in cs.items()},
        "thresholds": thresholds,
        "cases": cases,
    }
    (bundle / "bundle.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    space = runs / "space"
    shutil.rmtree(space, ignore_errors=True)
    ignore = shutil.ignore_patterns("__pycache__")
    shutil.copytree(ROOT / "src", space / "src", ignore=ignore)
    shutil.copytree(ROOT / "app", space / "app", ignore=ignore)
    shutil.move(space / "app" / "Dockerfile", space / "Dockerfile")
    for name in ("pyproject.toml", "LICENSE"):
        shutil.copy(ROOT / name, space)
    (space / "README.md").write_text(SPACE_README, encoding="utf-8")
    size = sum(f.stat().st_size for f in space.rglob("*") if f.is_file()) / 1e6
    print(f"{len(cases)} preset scans, rehearsal: {info['rehearsal']}; {space} is {size:.0f} MB")


if __name__ == "__main__":
    main()
