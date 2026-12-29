"""One row per lesion, method and acceleration. All statistics start from this table."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from ..config.schema import MaskConfig
from ..data.cases import Case, average
from ..lesions import (
    brain_like_mask,
    choose_sites,
    disc_profile,
    head_mask,
    insert_lesion,
    lesion_amplitude,
)
from ..lesions.measure import local_contrast, local_noise
from ..physics.masks import case_mask
from .metrics import lesion_recovery, slice_metrics

SIZES_MM = (3, 5, 8, 12)
LEVELS = {"T1": (-0.1, -0.2, -0.4), "T2": (0.15, 0.3, 0.6), "FLAIR": (0.15, 0.3, 0.6)}
SLICES = (3, 4, 5)  # deep white matter without deep grey matter
PER_SLICE = 2
# SSIM falls when the reference is noisier. Test subjects have more repetitions than
# validation subjects, so SSIM always uses the validation number of references.
SSIM_REFERENCES = {"T1": 2, "T2": 2, "FLAIR": 1}

# (kspace, mask, contrast, acceleration) -> (image, disagreement map or None)
Method = Callable[..., tuple[torch.Tensor, torch.Tensor | None]]


@dataclass
class Tables:
    lesions: list[dict]
    clean: list[dict]


@torch.no_grad()
def subject_tables(
    cases: dict[str, Case],
    methods: dict[str, Method],
    masks: MaskConfig,
    sizes=SIZES_MM,
    slices=SLICES,
) -> Tables:
    """Insert every lesion at every site of one subject and measure what each method keeps.

    `kept` is the share of the reference lesion contrast that survives. It compares
    reconstructions with and without the lesion, so it needs the ground truth.
    `disagreement` and `local_contrast` see only the reconstruction with the lesion.
    """
    references = {name: case.reference() for name, case in cases.items()}
    sites = choose_sites(
        {n: r.cpu().numpy() for n, r in references.items()}, list(slices), PER_SLICE
    )
    # One batch entry per site, so each lesion is reconstructed on its own.
    placed = [(s, i, c) for s in slices for i, c in enumerate(sites[s])]
    out = Tables([], [])
    if not placed:
        return out
    used, centers = [p[0] for p in placed], [p[2] for p in placed]

    for name, case in cases.items():
        device = case.kspace.device
        kspace, reference = case.kspace[used], references[name][used]
        others = [k[used] for k in case.references]
        few = SSIM_REFERENCES[name]
        ssim_volume = average(case.references[:few])
        peak = float(ssim_volume.max())
        head = head_mask(references[name].cpu().numpy())[used]
        # Bright scalp fat disagrees most and would hide everything inside the brain, so
        # flags are judged in the inner region, where the lesions are.
        inside = torch.from_numpy(brain_like_mask(head)).to(device)
        head = torch.from_numpy(head).to(device)
        setups = [
            (method, acc, case_mask(case.study, name, acc, frac).to(device), run)
            for acc, frac in zip(masks.accelerations, masks.center_fractions, strict=True)
            for method, run in methods.items()
        ]

        plain = {}
        for method, acc, mask, run in setups:
            image, spread = run(kspace, mask, name, acc)
            plain[method, acc] = image
            scores = slice_metrics(image / peak, ssim_volume[used] / peak, head, peak=1.0)
            for i, (s, site, _) in enumerate(placed):
                if site:
                    continue  # the same slice again
                out.clean.append(
                    {
                        "study": case.study,
                        "contrast": name,
                        "acc": acc,
                        "method": method,
                        "slice": s,
                        "ssim": float(scores["ssim_head"][i]),
                        "psnr": float(scores["psnr_head"][i]),
                        "disagreement_p95": float(torch.quantile(spread[i][inside[i]], 0.95))
                        if spread is not None
                        else None,
                    }
                )

        for size in sizes:
            profiles = torch.stack([disc_profile(c, size, device=device) for c in centers])
            core = profiles > 0.5
            area = core.sum((1, 2))
            noise = [local_noise(reference[i], c, size) for i, c in enumerate(centers)]
            for level, change in enumerate(LEVELS[name]):
                amplitude = torch.tensor(
                    [lesion_amplitude(reference[i], c, change) for i, c in enumerate(centers)],
                    device=device,
                )
                lesioned_refs = [insert_lesion(k, name, profiles, amplitude) for k in others]
                ref_with = average(lesioned_refs)
                ssim_ref = average(lesioned_refs[:few])
                visible = ((ref_with - reference) * core).sum((1, 2)) / area
                lesioned = insert_lesion(kspace, name, profiles, amplitude)
                for method, acc, mask, run in setups:
                    image, spread = run(lesioned, mask, name, acc)
                    kept = lesion_recovery(image, plain[method, acc], ref_with, reference, profiles)
                    ssim = slice_metrics(image / peak, ssim_ref / peak, head, peak=1.0)
                    for i, (s, site, center) in enumerate(placed):
                        sign = 1 if change > 0 else -1
                        out.lesions.append(
                            {
                                "study": case.study,
                                "contrast": name,
                                "acc": acc,
                                "method": method,
                                "size": size,
                                "level": level,
                                "slice": s,
                                "site": site,
                                "cnr": abs(float(visible[i])) / noise[i],
                                "kept": float(kept[i]),
                                "ssim": float(ssim["ssim_head"][i]),
                                "disagreement": float((spread[i] * core[i]).sum() / area[i])
                                if spread is not None
                                else None,
                                "local_contrast": sign * local_contrast(image[i], center, size),
                            }
                        )
    return out
