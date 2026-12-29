"""The demo's computations. They call the same functions as the study."""

from __future__ import annotations

import base64
import io
import json
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lfmri.baselines import compressed_sensing, zero_filled
from lfmri.config import ExperimentConfig
from lfmri.data.cases import average
from lfmri.data.repack import decode
from lfmri.eval.ensemble import Ensemble
from lfmri.eval.lesion_table import LEVELS, SIZES_MM, SSIM_REFERENCES
from lfmri.eval.metrics import lesion_recovery, slice_metrics
from lfmri.lesions import brain_like_mask, disc_profile, insert_lesion, lesion_amplitude
from lfmri.lesions.measure import local_noise
from lfmri.physics import case_mask, shift_kspace

METHODS = {
    "unrolled": "Unrolled network",
    "unet": "U-Net",
    "cs": "Compressed sensing",
    "zero_filled": "Zero-filled",
}
FLAG_RGB = (244, 114, 48)
MIN_CNR, LOST_BELOW = 3.0, 0.5


class UnknownChoice(ValueError):
    pass


def _png(array: np.ndarray, mode: str) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array, mode).save(buffer, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class Demo:
    """Loads a bundle made by scripts/make_space.py. Everything is preset: the demo
    accepts no files and stores nothing about visitors."""

    def __init__(self, bundle: Path, device: str = "cpu"):
        self.info = json.loads((bundle / "bundle.json").read_text(encoding="utf-8"))
        self.device = device
        with np.load(bundle / "cases.npz") as arrays:
            self.arrays = {k: arrays[k] for k in arrays.files}
        self.ensembles = {}
        for kind, settings in self.info["configs"].items():
            config = ExperimentConfig(**settings)
            files = sorted((bundle / "models").glob(f"{kind}-seed*.pt"))
            self.ensembles[kind] = (config, Ensemble(config, files, device))
        self._busy = threading.Lock()  # one reconstruction at a time on a small CPU
        self.run = lru_cache(maxsize=256)(self._run)

    def options(self) -> dict:
        return {
            "rehearsal": self.info["rehearsal"],
            "cases": [
                {"id": k, "label": c["label"], "contrast": c["contrast"]}
                for k, c in self.info["cases"].items()
            ],
            "methods": [{"id": k, "label": v} for k, v in METHODS.items()],
            "accelerations": [2, 4],
            "sizes_mm": list(SIZES_MM),
            "changes": {c: [round(100 * x) for x in xs] for c, xs in LEVELS.items()},
        }

    def _check(self, case, method, acc, size, level) -> None:
        known = (
            case in self.info["cases"],
            method in METHODS,
            acc in (2, 4),
            size == 0 or size in SIZES_MM,
            level in (0, 1, 2),
        )
        if not all(known):
            raise UnknownChoice("not one of the preset choices")

    @torch.inference_mode()
    def _run(self, case: str, method: str, acc: int, size: int, level: int) -> dict:
        """`size` 0 means no lesion."""
        self._check(case, method, acc, size, level)
        with self._busy:
            return self._compute(case, method, acc, size, level)

    def _compute(self, case, method, acc, size, level) -> dict:
        about = self.info["cases"][case]
        contrast, center = about["contrast"], tuple(about["center"])
        repetitions = [
            torch.from_numpy(decode(self.arrays[f"{case}/{i}"], scale))[None].to(self.device)
            for i, scale in enumerate(about["scales"])
        ]
        kspace = repetitions[0]
        others = [
            shift_kspace(k, -dy, -dx)
            for k, (dy, dx) in zip(repetitions[1:], about["shifts"], strict=True)
        ]
        head = np.unpackbits(self.arrays[f"{case}/head"]).astype(bool).reshape(1, 256, 256)
        inside = torch.from_numpy(brain_like_mask(head)).to(self.device)
        head = torch.from_numpy(head).to(self.device)
        config = next(iter(self.ensembles.values()))[0]
        fraction = dict(
            zip(config.masks.accelerations, config.masks.center_fractions, strict=True)
        )[acc]
        mask = case_mask(about["study"], contrast, acc, fraction).to(self.device)

        def reconstruct(k):
            if method == "zero_filled":
                return zero_filled(k, mask), None
            if method == "cs":
                return compressed_sensing(
                    k, mask, self.info["cs_weights"][contrast][str(acc)]
                ), None
            return self.ensembles[method][1](k, mask)

        reference, lesion = average(others), None
        if size:
            profile = disc_profile(center, size, device=self.device)[None]
            change = LEVELS[contrast][level]
            amplitude = torch.tensor(
                [lesion_amplitude(reference[0], center, change)], device=self.device
            )
            core = profile > 0.5
            plain, plain_reference = reconstruct(kspace)[0], reference
            noise = local_noise(plain_reference[0], center, size)
            kspace = insert_lesion(kspace, contrast, profile, amplitude)
            others = [insert_lesion(k, contrast, profile, amplitude) for k in others]
            reference = average(others)

        image, spread = reconstruct(kspace)
        few = average(others[: SSIM_REFERENCES[contrast]])
        ssim = slice_metrics(image / about["peak"], few / about["peak"], head, peak=1.0)
        limits = self.info["thresholds"][f"{method}/{contrast}/{acc}x"]
        if size:
            seen = float(((reference - plain_reference) * core).sum() / core.sum())
            kept = float(lesion_recovery(image, plain, reference, plain_reference, profile)[0])
            lesion = {
                "center": list(center),
                "size_mm": size,
                "cnr": abs(seen) / noise,
                "visible": abs(seen) / noise >= MIN_CNR,
                "kept": kept,
                "lost": kept < LOST_BELOW,
            }
            if spread is not None:
                value = float((spread * core).sum() / core.sum())
                lesion |= {"disagreement": value, "flagged": value >= limits["flag"]}

        top = float(torch.quantile(reference.flatten(), 0.997))

        def gray(x):
            return _png((x[0] / top).clamp(0, 1).mul(255).byte().cpu().numpy(), "L")

        out = {
            "reference": gray(reference),
            "reconstruction": gray(image),
            "ssim": float(ssim["ssim_head"][0]),
            "good_ssim": limits["ssim"],
            "lesion": lesion,
            "flags": None,
            "flagged_share": None,
        }
        if spread is not None:
            flagged = (spread[0] >= limits["flag"]) & inside[0]
            overlay = np.zeros((256, 256, 4), np.uint8)
            overlay[flagged.cpu().numpy()] = (*FLAG_RGB, 150)
            out["flags"] = _png(overlay, "RGBA")
            out["flagged_share"] = float(flagged.sum() / inside.sum())
        return out
