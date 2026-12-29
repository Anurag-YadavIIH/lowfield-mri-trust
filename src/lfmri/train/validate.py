"""Validation during training, on Val-A only.

Slices, masks, references and metrics are the ones the baselines were scored with
(scripts/run_baselines.py), so the numbers can be compared directly.
"""

from __future__ import annotations

from collections import defaultdict

import torch

from ..config.schema import MaskConfig
from ..data.shards import Shards
from ..eval.metrics import slice_metrics
from ..lesions import head_mask
from ..physics.masks import case_mask

VAL_SLICES = [4, 7, 10, 13]


class Validator:
    """Holds the validation slices in memory (about 8 MB per subject and contrast)."""

    def __init__(self, shards: Shards, masks: MaskConfig, device, studies=None, split="val_a"):
        self.masks, self.device = masks, device
        shifts = shards.shifts()
        self.cases = []
        for key in shards.groups(split, studies):
            case = shards.case(key, shifts, device)
            reference = case.reference()
            head = torch.from_numpy(head_mask(reference.cpu().numpy()))
            self.cases.append(
                {
                    "key": key,
                    "kspace": case.kspace[VAL_SLICES].cpu(),
                    "reference": reference[VAL_SLICES].cpu(),
                    "head": head[VAL_SLICES],
                    "peak": float(reference.max()),  # of the whole volume
                }
            )
        if not self.cases:
            raise ValueError(f"no {split} cases found")

    @torch.no_grad()
    def score(self, reconstruct) -> dict[str, float]:
        """Mean over subjects per contrast and acceleration, for `reconstruct(kspace, mask)`.

        "score" averages head PSNR over all six cells. It picks the best checkpoint.
        PSNR is used instead of SSIM because this project questions SSIM.
        """
        cells = defaultdict(list)
        for case in self.cases:
            kspace, reference, head = (
                case[k].to(self.device) for k in ("kspace", "reference", "head")
            )
            for acc, frac in zip(
                self.masks.accelerations, self.masks.center_fractions, strict=True
            ):
                mask = case_mask(*case["key"], acc, frac).to(self.device)
                image = reconstruct(kspace, mask) / case["peak"]
                values = slice_metrics(image, reference / case["peak"], head, peak=1.0)
                for name in ("psnr_head", "ssim_head"):
                    cells[f"{name}/{case['key'][1]}/{acc}x"].append(float(values[name].mean()))
        out = {k: sum(v) / len(v) for k, v in sorted(cells.items())}
        psnr = [v for k, v in out.items() if k.startswith("psnr_head")]
        return out | {"score": sum(psnr) / len(psnr)}
