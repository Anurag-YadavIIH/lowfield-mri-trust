"""Build src/lfmri/data/splits.json from study lists and hashed patient IDs.

Input: a JSON file {"train": {study: patient_id}, "val": {...}, "motion": {...},
"test_patients": {...}}. For test, only the patient_id field was read, never an image.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from lfmri.data.splits import SPLIT_FILE, SPLIT_SEED, find_leaks, split_val


def main(source: str) -> None:
    raw = json.loads(Path(source).read_text(encoding="utf-8"))
    patients = {k: dict(sorted(raw[k].items())) for k in ("train", "val", "motion")}
    patients["test"] = dict(sorted(raw["test_patients"].items()))
    leaks = find_leaks(patients)
    if leaks:
        raise SystemExit(f"patients shared between subsets: {leaks}")
    val_a, val_b = split_val(patients["val"])
    result = {
        "source": "M4Raw v1.6, doi:10.5281/zenodo.8056074",
        "seed": SPLIT_SEED,
        "train": sorted(patients["train"]),
        "val_a": val_a,
        "val_b": val_b,
        "motion": sorted(patients["motion"]),
        "test": sorted(patients["test"]),
        "patients": patients,
    }
    SPLIT_FILE.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, group in patients.items():
        print(f"{name}: {len(group)} studies, {len(set(group.values()))} patients")
    print("shared patients: none")


if __name__ == "__main__":
    main(sys.argv[1])
