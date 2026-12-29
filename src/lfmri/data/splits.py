"""Subject-level splits.

The official train, val, motion and test subsets are kept. Official val is
divided into val_a (model choice, tuning) and val_b (thresholds). Studies that
share a patient_id always stay together.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SPLIT_SEED = 20230602
SPLIT_FILE = Path(__file__).with_name("splits.json")
NAMES = ("train", "val_a", "val_b", "motion", "test")


def split_val(patients: dict[str, str], seed: int = SPLIT_SEED) -> tuple[list[str], list[str]]:
    """Halve the val studies, keeping all studies of one patient on one side."""
    groups: dict[str, list[str]] = {}
    for study in sorted(patients):
        groups.setdefault(patients[study], []).append(study)
    # Order by first study, not by hash, so the result is easy to reproduce.
    ordered = sorted(groups.values())
    random.Random(seed).shuffle(ordered)
    a: list[str] = []
    b: list[str] = []
    for group in ordered:
        (a if len(a) <= len(b) else b).extend(group)
    return sorted(a), sorted(b)


def find_leaks(patients: dict[str, dict[str, str]]) -> list[tuple[str, str, str]]:
    """Patients that appear in more than one subset, as (patient, subset, subset)."""
    names = sorted(patients)
    leaks = []
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            shared = set(patients[first].values()) & set(patients[second].values())
            leaks += [(p, first, second) for p in sorted(shared)]
    return leaks


def load_splits(path: Path = SPLIT_FILE) -> dict[str, list[str]]:
    splits = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if k in NAMES}
    everything = [s for studies in splits.values() for s in studies]
    if set(splits) != set(NAMES) or len(everything) != len(set(everything)):
        raise ValueError("splits.json is incomplete or a study appears twice")
    return splits
