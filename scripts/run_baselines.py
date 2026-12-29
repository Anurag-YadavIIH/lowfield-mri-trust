"""Tune compressed sensing on Val-A and compare it with zero-filling.

    python scripts/run_baselines.py            # all Val-A cases, resumes if interrupted
    python scripts/run_baselines.py --limit 1  # quick timing check

Every candidate weight is scored on the same slices, so one pass gives both the
tuning curve and the comparison. The weight is chosen by head PSNR, not SSIM,
because this project questions SSIM. Val-A results are tuned, so they are
slightly optimistic for compressed sensing.

The method "full" is the fully sampled input scored against the reference. The two
differ only by noise and motion, so it shows how much of the error is not due to
undersampling. Denoising methods can score above it.
"""

from __future__ import annotations

import argparse
import csv
import statistics as st
import time
from collections import defaultdict
from pathlib import Path

import torch
import yaml

from lfmri.baselines import compressed_sensing, zero_filled
from lfmri.config import resolve_paths
from lfmri.config.schema import MaskConfig
from lfmri.data.cases import average, group_files, load_case
from lfmri.data.splits import load_splits
from lfmri.eval.metrics import slice_metrics
from lfmri.lesions import head_mask
from lfmri.physics import case_mask

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = [0.004, 0.008, 0.016, 0.032, 0.064, 0.128]
SLICES = [4, 7, 10, 13]
METRICS = ["ssim", "ssim_head", "psnr", "psnr_head", "nmse"]
FIELDS = ["study", "contrast", "acc", "method", "weight", "slice", *METRICS, "dy", "dx", "dz"]


def run_case(files: list[Path], device: str) -> list[dict]:
    case = load_case(files, device)
    reference = case.reference()
    head = torch.from_numpy(head_mask(reference.cpu().numpy())).to(device)
    kspace, masks = case.kspace[SLICES], MaskConfig()
    # The data range must come from the whole volume, so scale before slicing.
    peak = reference.max()
    ref, head = reference[SLICES] / peak, head[SLICES]
    worst = max(case.shifts, key=lambda s: s[0] ** 2 + s[1] ** 2)
    rows = []

    def score(image, acc, method, weight):
        values = slice_metrics(image / peak, ref, head, peak=1.0)
        for i, s in enumerate(SLICES):
            row = {m: round(float(values[m][i]), 6) for m in METRICS}
            shift = {k: round(v, 3) for k, v in zip(("dy", "dx", "dz"), worst, strict=True)}
            rows.append(
                {"study": case.study, "contrast": case.contrast, "acc": acc, "method": method}
                | {"weight": weight, "slice": s}
                | row
                | shift
            )

    score(average([kspace]), 1, "full", 0)
    for acc, frac in zip(masks.accelerations, masks.center_fractions, strict=True):
        mask = case_mask(case.study, case.contrast, acc, frac).to(device)
        score(zero_filled(kspace, mask), acc, "zero_filled", 0)
        for weight in WEIGHTS:
            score(compressed_sensing(kspace, mask, weight), acc, "cs", weight)
    return rows


def summarise(table: Path) -> None:
    """Average slices within a subject first, then report over subjects."""
    groups = defaultdict(lambda: defaultdict(list))
    with open(table, newline="") as f:
        for r in csv.DictReader(f):
            key = (r["contrast"], int(r["acc"]), r["method"], float(r["weight"]))
            groups[key][r["study"]].append([float(r[m]) for m in METRICS])
    subject = {
        key: {s: [st.mean(col) for col in zip(*rows, strict=True)] for s, rows in studies.items()}
        for key, studies in groups.items()
    }
    chosen, column = {}, {m: i for i, m in enumerate(METRICS)}

    def mean(key, metric):
        return st.mean(v[column[metric]] for v in subject[key].values())

    print(
        "contrast acc  weight   | SSIM head zf -> cs (full) | PSNR head zf -> cs (full) | subjects"
    )
    for contrast in ("T1", "T2", "FLAIR"):
        for acc in (2, 4):
            keys = [k for k in subject if k[:3] == (contrast, acc, "cs")]
            if not keys:
                continue
            best = max(keys, key=lambda k: mean(k, "psnr_head"))
            chosen.setdefault(contrast, {})[acc] = best[3]
            zf, full = (contrast, acc, "zero_filled", 0.0), (contrast, 1, "full", 0.0)
            edge = " (edge of grid!)" if best[3] in (WEIGHTS[0], WEIGHTS[-1]) else ""
            cells = " | ".join(
                f"{mean(zf, m):.{d}f} -> {mean(best, m):.{d}f} ({mean(full, m):.{d}f})"
                for m, d in (("ssim_head", 3), ("psnr_head", 2))
            )
            print(f"{contrast:8} {acc}x  {best[3]:<8} | {cells} | {len(subject[best])}{edge}")
    (table.parent / "cs_weights.yaml").write_text(yaml.safe_dump(chosen))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="stop after this many new cases")
    parser.add_argument("--summary", action="store_true", help="only print the summary")
    args = parser.parse_args()
    paths = resolve_paths(repo_root=ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    table = paths.out_root / "baselines" / "val_a.csv"
    table.parent.mkdir(parents=True, exist_ok=True)

    if not args.summary:
        done = set()
        if table.exists():
            with open(table, newline="") as f:
                done = {(r["study"], r["contrast"]) for r in csv.DictReader(f)}
        val_a = set(load_splits()["val_a"])
        cases = group_files(paths.data_root / "m4raw" / "val")
        todo = [k for k in cases if k[0] in val_a and k not in done][: args.limit]
        for i, key in enumerate(todo):
            start = time.time()
            rows = run_case(cases[key], device)
            new = not table.exists()
            # Rows of a case are written together, so an interrupted case is redone.
            with open(table, "a", newline="") as f:
                writer = csv.DictWriter(f, FIELDS)
                if new:
                    writer.writeheader()
                writer.writerows(rows)
            print(f"{i + 1}/{len(todo)} {'_'.join(key)} {time.time() - start:.0f}s", flush=True)
    summarise(table)


if __name__ == "__main__":
    main()
