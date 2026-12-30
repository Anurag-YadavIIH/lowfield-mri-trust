"""The planned analysis: thresholds from Val-B, then two primary tests on the test set.

Every choice that could be tuned lives in `Plan`, which mirrors protocol.md.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .stats import auc, holm, per_subject, sign_flip_p, subject_bootstrap


@dataclass(frozen=True)
class Plan:
    method: str = "unrolled"
    acc: int = 4
    size: int = 3
    level: int = 2  # strong: T1 -40%, T2 and FLAIR +60%
    min_cnr: float = 3.0  # visible in the reference
    lost_below: float = 0.5  # share of contrast kept
    max_loss_rate: float = 0.10  # null value of primary test 1
    useful_auc: float = 0.70
    draws: int = 10_000


NUMERIC = (
    "acc size level slice site cnr kept ssim psnr disagreement local_contrast disagreement_p95"
).split()


class Table:
    """A CSV as NumPy columns."""

    def __init__(self, columns: dict[str, np.ndarray]):
        self.columns = columns

    @classmethod
    def read(cls, path: Path) -> Table:
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        return cls.of(rows)

    @classmethod
    def of(cls, rows: list[dict]) -> Table:
        def column(name):
            if name in NUMERIC:
                return np.array(
                    [np.nan if r[name] in ("", None) else float(r[name]) for r in rows], float
                )
            return np.array([r[name] for r in rows])

        return cls({name: column(name) for name in rows[0]})

    def __getitem__(self, name: str) -> np.ndarray:
        return self.columns[name]

    def __len__(self) -> int:
        return len(next(iter(self.columns.values())))

    def where(self, keep: np.ndarray) -> Table:
        return Table({k: v[keep] for k, v in self.columns.items()})

    def select(self, **equal) -> Table:
        keep = np.ones(len(self), bool)
        for name, value in equal.items():
            keep &= self[name] == value
        return self.where(keep)


def fit_thresholds(clean: Table) -> dict:
    """From Val-B slices without lesions, per method, contrast and acceleration.

    `ssim`: the median, so "good" means at least as good as a typical slice.
    `flag`: the disagreement that a typical slice exceeds in 5% of the inner brain.
    """
    out: dict = {}
    for method in np.unique(clean["method"]):
        for contrast in np.unique(clean["contrast"]):
            for acc in np.unique(clean["acc"]):
                part = clean.select(method=method, contrast=contrast, acc=acc)
                if len(part) == 0:
                    continue
                p95 = part["disagreement_p95"]
                out[f"{method}/{contrast}/{int(acc)}x"] = {
                    "ssim": float(np.median(part["ssim"])),
                    "flag": float(np.median(p95)) if np.isfinite(p95).all() else None,
                    "slices": len(part),
                    "subjects": len(np.unique(part["study"])),
                }
    return out


def _limits(table: Table, thresholds: dict, name: str) -> np.ndarray:
    keys = zip(table["method"], table["contrast"], table["acc"], strict=True)
    return np.array([thresholds[f"{m}/{c}/{int(a)}x"][name] for m, c, a in keys], float)


def loss_in_good_slices(table: Table, thresholds: dict, plan: Plan) -> dict:
    """Primary test 1: how often visible lesions are lost although SSIM is good."""
    visible = table.where(table["cnr"] >= plan.min_cnr)
    good = visible.where(visible["ssim"] >= _limits(visible, thresholds, "ssim"))
    out = {"lesions": len(table), "visible": len(visible), "in_good_slices": len(good)}
    if len(good) == 0:
        return out | {"loss_rate": float("nan"), "p": float("nan"), "subjects": 0}
    lost = (good["kept"] < plan.lost_below).astype(float)
    # One rate per subject first: a subject drawn twice must also count twice.
    names, rates = per_subject(lost, good["study"])
    interval = subject_bootstrap(
        lambda rows: float(rates[rows].mean()),
        names,
        plan.max_loss_rate,
        plan.draws,
    )
    return out | {
        "lost": int(lost.sum()),
        "subjects": len(rates),
        "loss_rate": float(rates.mean()),
        "low": interval.low,
        "high": interval.high,
        "p": sign_flip_p(rates - plan.max_loss_rate),
    }


def flag_quality(table: Table, thresholds: dict, plan: Plan) -> dict:
    """Primary test 2: does disagreement separate lost from kept lesions?"""
    visible = table.where(table["cnr"] >= plan.min_cnr)
    lost = visible["kept"] < plan.lost_below
    out = {"visible": len(visible), "lost": int(lost.sum())}
    if len(visible) == 0 or not np.isfinite(visible["disagreement"]).all():
        return out | {"auc": float("nan"), "p": float("nan"), "useful": False}
    spread = visible["disagreement"]
    # Scores inside one contrast only: contrasts differ in noise and so in disagreement.
    contrast = visible["contrast"]
    # Reported, not required: at one lesion strength it nearly equals the contrast kept.
    faint = -visible["local_contrast"]

    def pooled(score, rows):
        """AUC within each contrast, averaged with the number of lost-kept pairs."""
        total = weight = 0.0
        for c in np.unique(contrast[rows]):
            r = rows[contrast[rows] == c]
            pairs = float(lost[r].sum()) * float((~lost[r]).sum())
            if pairs:
                total, weight = total + pairs * auc(score[r], lost[r]), weight + pairs
        return total / weight if weight else float("nan")

    main = subject_bootstrap(lambda r: pooled(spread, r), visible["study"], 0.5, plan.draws)
    rival = subject_bootstrap(lambda r: pooled(faint, r), visible["study"], 0.5, plan.draws)
    gain = subject_bootstrap(
        lambda r: pooled(spread, r) - pooled(faint, r), visible["study"], 0.0, plan.draws
    )
    flagged = spread >= _limits(visible, thresholds, "flag")
    return out | {
        "auc": main.estimate,
        "low": main.low,
        "high": main.high,
        "p": main.p_not_above,
        "defined_resamples": main.used,
        "local_contrast_auc": rival.estimate,
        "gain_over_local_contrast": gain.estimate,
        "gain_low": gain.low,
        "gain_high": gain.high,
        "lost_flagged": float(flagged[lost].mean()) if lost.any() else float("nan"),
        "kept_flagged": float(flagged[~lost].mean()) if (~lost).any() else float("nan"),
        "useful": bool(main.low >= plan.useful_auc),
    }


def analyse(lesions: Table, thresholds: dict, plan: Plan) -> dict:
    """Both primary tests with Holm correction, then every cell without p-value claims."""
    primary = lesions.select(method=plan.method, acc=plan.acc, size=plan.size, level=plan.level)
    first = loss_in_good_slices(primary, thresholds, plan)
    second = flag_quality(primary, thresholds, plan)
    first["p_holm"], second["p_holm"] = holm([first["p"], second["p"]])
    # The cut-off for "lost" is a choice, so show how much the answers depend on it.
    other = {}
    for cut in (0.4, 0.6):
        changed = replace(plan, lost_below=cut)
        loss = loss_in_good_slices(primary, thresholds, changed)
        flag = flag_quality(primary, thresholds, changed)
        other[f"lost_below_{cut}"] = {
            "loss_rate": [loss["loss_rate"], loss.get("low"), loss.get("high")],
            "auc": [flag["auc"], flag.get("low"), flag.get("high")],
        }
    cells = []
    for method in np.unique(lesions["method"]):
        for acc in np.unique(lesions["acc"]):
            for size in np.unique(lesions["size"]):
                for level in np.unique(lesions["level"]):
                    part = lesions.select(method=method, acc=acc, size=size, level=level)
                    if len(part) == 0:
                        continue
                    visible = part["cnr"] >= plan.min_cnr
                    cells.append(
                        {
                            "method": str(method),
                            "acc": int(acc),
                            "size": int(size),
                            "level": int(level),
                            "lesions": len(part),
                            "visible": int(visible.sum()),
                            "kept_mean": float(part["kept"].mean()),
                            "lost_all": float((part["kept"] < plan.lost_below).mean()),
                            "lost_visible": float((part["kept"][visible] < plan.lost_below).mean())
                            if visible.any()
                            else None,
                        }
                    )
    return {
        "plan": asdict(plan),
        "subjects": len(np.unique(lesions["study"])),
        "primary_1_loss_in_good_slices": first,
        "primary_2_disagreement": second,
        "other_cut_offs": other,
        "cells": cells,
    }
