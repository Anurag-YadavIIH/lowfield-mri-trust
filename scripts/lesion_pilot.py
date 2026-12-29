"""Lesion pilot on TRAINING subjects only: python scripts/lesion_pilot.py

For each planned size and contrast: is the lesion visible in the reference, and how
much of it do the baselines keep? Used to fix the lesion grid in protocol.md before
any network is trained. Writes a table and a picture to runs/lesion_pilot.
"""

from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
import torch
import yaml

from lfmri.baselines import compressed_sensing, zero_filled
from lfmri.config import resolve_paths
from lfmri.config.schema import MaskConfig
from lfmri.data.cases import average, group_files, load_case
from lfmri.data.splits import load_splits
from lfmri.eval.metrics import lesion_recovery
from lfmri.lesions import choose_sites, disc_profile, insert_lesion, lesion_amplitude
from lfmri.lesions.insert import PIXEL_MM
from lfmri.physics import case_mask

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIZES_MM = [3, 5, 8, 12]
CONTRASTS = {"T1": [-0.1, -0.2, -0.4], "T2": [0.15, 0.3, 0.6], "FLAIR": [0.15, 0.3, 0.6]}
# Slices run from the top of the head down. 3-5 hold deep white matter and
# no deep grey matter; from about 9 on come the midbrain, cerebellum and orbits.
SLICES = [3, 4, 5]
PER_SLICE = 2


def local_noise(image: torch.Tensor, center: tuple[int, int], size_mm: float) -> float:
    """Standard deviation in a ring around the site, after removing a linear trend."""
    r = torch.arange(-14, 15, device=image.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(r, r, indexing="ij")
    radius = torch.sqrt(yy**2 + xx**2) * PIXEL_MM
    ring = (radius > size_mm / 2 + 1) & (radius < max(7.0, size_mm / 2 + 3))
    y, x = center
    values = image[y - 14 : y + 15, x - 14 : x + 15][ring]
    design = torch.stack([torch.ones_like(yy[ring]), yy[ring], xx[ring]], 1)
    fit = torch.linalg.lstsq(design.cpu(), values.cpu()[:, None]).solution
    return float((values.cpu() - (design.cpu() @ fit)[:, 0]).std())


def main() -> None:
    paths = resolve_paths(repo_root=ROOT)
    out = paths.out_root / "lesion_pilot"
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = set(load_splits()["train"])
    groups = group_files(paths.data_root / "m4raw" / "train")
    studies = sorted({s for s, _ in groups if s in train})
    weights_file = paths.out_root / "baselines" / "cs_weights.yaml"
    weights = yaml.safe_load(weights_file.read_text()) if weights_file.exists() else None
    masks = MaskConfig()
    rows, example = [], None

    for study in studies:
        cases = {c: load_case(groups[study, c], device) for c in CONTRASTS}
        refs = {c: case.reference() for c, case in cases.items()}
        # Contrasts are not registered to each other: offsets are about 1 px, sites are 14 mm wide.
        sites = choose_sites({c: r.cpu().numpy() for c, r in refs.items()}, SLICES, PER_SLICE)
        # One batch entry per site, so each lesion is reconstructed on its own.
        used = [s for s in SLICES for _ in sites[s]]
        if not used:
            print(study, "no site found")
            continue
        centers = [c for s in SLICES for c in sites[s]]
        for name, case in cases.items():
            kspace = case.kspace[used]
            others = [k[used] for k in case.references]
            ref = refs[name][used]
            recons = {}
            for acc, frac in zip(masks.accelerations, masks.center_fractions, strict=True):
                mask = case_mask(study, name, acc, frac).to(device)
                weight = weights[name][acc] if weights else 0.004
                recons[f"zf{acc}"] = lambda k, m=mask: zero_filled(k, m)
                recons[f"cs{acc}"] = lambda k, m=mask, w=weight: compressed_sensing(k, m, w)
            plain = {key: f(kspace) for key, f in recons.items()}
            for size in SIZES_MM:
                profiles = torch.stack([disc_profile(c, size, device=device) for c in centers])
                noise = [local_noise(ref[i], c, size) for i, c in enumerate(centers)]
                for level, contrast in enumerate(CONTRASTS[name]):
                    amp = torch.tensor(
                        [lesion_amplitude(ref[i], c, contrast) for i, c in enumerate(centers)],
                        device=device,
                    )
                    ref_with = average([insert_lesion(k, name, profiles, amp) for k in others])
                    core = profiles > 0.5
                    change = ((ref_with - ref) * core).sum((1, 2)) / core.sum((1, 2))
                    lesioned = insert_lesion(kspace, name, profiles, amp)
                    kept = {}
                    for key, f in recons.items():
                        image = f(lesioned)
                        kept[key] = lesion_recovery(image, plain[key], ref_with, ref, profiles)
                        if (name, size, level, key) == ("FLAIR", 5, 1, "cs4") and example is None:
                            example = (centers[0], ref[0], ref_with[0], plain[key][0], image[0])
                    for i, s in enumerate(used):
                        rows.append(
                            {
                                "study": study,
                                "contrast": name,
                                "size": size,
                                "level": level,
                                "slice": s,
                                "cnr": abs(float(change[i])) / noise[i],
                            }
                            | {k: float(v[i]) for k, v in kept.items()}
                        )
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
        for ax, (name, r) in zip(axes, refs.items(), strict=True):
            ax.imshow(r[used[0]].cpu(), cmap="gray")
            ax.plot(centers[0][1], centers[0][0], "o", mfc="none", mec="tab:orange", ms=14)
            ax.set_title(f"{name}, slice {used[0]}")
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / f"sites_{study}.png", dpi=90)
        plt.close(fig)

    with open(out / "pilot.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    table = defaultdict(list)
    for r in rows:
        table[r["contrast"], r["size"], r["level"]].append(r)
    print(f"{len(studies)} subjects, tuned CS weights: {bool(weights)}")
    print("contrast size change | CNR in reference | seen (CNR>=3) | kept: zf2 cs2 zf4 cs4")
    for (name, size, level), group in table.items():
        cnr = [r["cnr"] for r in group]
        kept = " ".join(
            f"{st.mean(r[k] for r in group):5.2f}" for k in ("zf2", "cs2", "zf4", "cs4")
        )
        seen = sum(c >= 3 for c in cnr)
        print(
            f"{name:6} {size:3}mm {CONTRASTS[name][level]:+.0%} | {st.mean(cnr):5.1f} "
            f"| {seen}/{len(cnr)} | {kept}"
        )

    if example:
        (y, x), *images = example
        titles = ["reference", "reference + 5 mm", "4x CS", "4x CS + 5 mm"]
        fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
        vmax = float(images[0].max()) * 0.8
        for ax, image, title in zip(axes, images, titles, strict=True):
            crop = image[y - 32 : y + 32, x - 32 : x + 32].cpu()
            ax.imshow(crop, cmap="gray", vmin=0, vmax=vmax)
            ax.set_title(title)
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "example_flair.png", dpi=100)


if __name__ == "__main__":
    main()
