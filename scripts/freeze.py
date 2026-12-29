"""Record SHA-256 hashes of everything the final test will use.

    python scripts/freeze.py     # writes locks/checkpoints.json; commit it

The test lock compares these hashes before it opens the test set, so no model can
be swapped or retrained unnoticed after this point.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lfmri.config import resolve_paths

ROOT = Path(__file__).resolve().parents[1]
FILES = [f"{kind}/seed{s}/best.pt" for kind in ("unet", "unrolled") for s in range(3)]
FILES.append("baselines/cs_weights.yaml")


def main() -> None:
    runs = resolve_paths(repo_root=ROOT).out_root
    missing = [f for f in FILES if not (runs / f).is_file()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    hashes = {f: hashlib.sha256((runs / f).read_bytes()).hexdigest() for f in FILES}
    target = ROOT / "locks" / "checkpoints.json"
    if target.exists() and json.loads(target.read_text(encoding="utf-8")) != hashes:
        raise SystemExit(f"{target} already holds different hashes; not overwriting it")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(hashes, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(hashes)} files hashed in {target}")


if __name__ == "__main__":
    main()
