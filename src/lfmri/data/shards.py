"""Training samples from memory-mapped shards.

A sample is one slice: one repetition is the input and the other repetitions form
the reference. Every repetition takes a turn as input, which gives 18,432 training
slices from 128 subjects.

Workers only copy 16-bit numbers. Decoding, alignment, averaging and coil maps run
on the GPU in `Batch.build`, with the same functions as the evaluation code.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..config.paths import MANIFEST
from ..config.schema import MaskConfig
from ..models.recon import prepare_input
from ..physics.align import estimate_shift, shift_kspace
from ..physics.coils import coil_maps, combine
from ..physics.fft import ifft2c
from ..physics.masks import N_COLUMNS, line_mask
from .cases import REFERENCE_MAP_WIDTH, Case, average
from .repack import COL_START, COL_STOP, STORED_SHAPE, decode
from .volumes import SHAPE

SHIFTS = "shifts.json"
MAX_REPS = 3


class Shards:
    """Read access to a repacked dataset."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        manifest = json.loads((self.root / MANIFEST).read_text(encoding="utf-8"))
        self.volumes: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for v in sorted(manifest["volumes"], key=lambda v: v["id"]):
            self.volumes[v["study"], v["contrast"]].append(v)
        self.volumes = dict(self.volumes)
        self._open: dict[str, np.ndarray] = {}

    def __getstate__(self):
        # A pickled memory map becomes a full copy, so each worker opens its own.
        return self.__dict__ | {"_open": {}}

    def stored(self, volume: dict) -> np.ndarray:
        name = volume["shard"]
        if name not in self._open:
            self._open[name] = np.load(self.root / name, mmap_mode="r")
        return self._open[name][volume["index"]]

    def groups(self, split: str, studies: list[str] | None = None) -> list[tuple[str, str]]:
        return [
            key
            for key, reps in self.volumes.items()
            if reps[0]["split"] == split and (studies is None or key[0] in studies)
        ]

    def kspace(self, volume: dict, device="cpu") -> torch.Tensor:
        return torch.from_numpy(decode(self.stored(volume), volume["scale"])).to(device)

    def shifts(self) -> dict[str, list[float]]:
        path = self.root / SHIFTS
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; run `lfmri shifts` first")
        return json.loads(path.read_text(encoding="utf-8"))

    def case(self, key: tuple[str, str], shifts: dict, device="cpu") -> Case:
        """The evaluation case of `load_case`, read from shards."""
        first, *others = self.volumes[key]
        moves = [shifts[f"{first['id']}>{v['id']}"] for v in others]
        references = [
            shift_kspace(self.kspace(v, device), -dy, -dx)
            for v, (dy, dx) in zip(others, moves, strict=True)
        ]
        return Case(*key, self.kspace(first, device), references, [(*m, 0.0) for m in moves])


def write_shifts(root: str | Path, device="cpu") -> dict[str, list[float]]:
    """Measure the in-plane shift between every pair of repetitions, once per dataset.

    "A>B" is the shift of B relative to A, for A before B.
    """
    shards, out = Shards(root), {}
    for reps in shards.volumes.values():
        images = [average([shards.kspace(v, device)]) for v in reps]
        for i, fixed in enumerate(images):
            for j in range(i + 1, len(images)):
                key = f"{reps[i]['id']}>{reps[j]['id']}"
                out[key] = [round(s, 4) for s in estimate_shift(fixed, images[j])]
    temporary = shards.root / (SHIFTS + ".tmp")
    temporary.write_text(json.dumps(out, indent=0), encoding="utf-8")
    os.replace(temporary, shards.root / SHIFTS)
    return out


class TrainSlices(Dataset):
    """Items are requested as (epoch, index), so the random mask depends only on
    (seed, epoch, index) and never on worker count or on resuming."""

    def __init__(
        self,
        shards: Shards,
        masks: MaskConfig,
        seed: int,
        studies: list[str] | None = None,
    ):
        self.shards, self.masks, self.seed = shards, masks, seed
        self.shifts = shards.shifts()
        self.items = [
            (key, rep, s)
            for key in shards.groups("train", studies)
            for rep in range(len(shards.volumes[key]))
            for s in range(SHAPE[0])
        ]
        if not self.items:
            raise ValueError("no training slices found")

    def __len__(self) -> int:
        return len(self.items)

    def _shift(self, a: dict, b: dict) -> tuple[float, float]:
        if a["rep"] < b["rep"]:
            return tuple(self.shifts[f"{a['id']}>{b['id']}"])
        dy, dx = self.shifts[f"{b['id']}>{a['id']}"]
        return -dy, -dx

    def __getitem__(self, request: tuple[int, int]) -> dict:
        epoch, index = request
        key, rep, s = self.items[index]
        reps = self.shards.volumes[key]
        ordered = [reps[rep]] + reps[:rep] + reps[rep + 1 :]

        parts = np.zeros((MAX_REPS, *STORED_SHAPE[1:]), np.float16)
        scales = np.zeros(MAX_REPS, np.float32)
        shifts = np.zeros((MAX_REPS - 1, 2), np.float64)
        weights = np.zeros(MAX_REPS - 1, np.float32)
        for i, volume in enumerate(ordered):
            parts[i] = self.shards.stored(volume)[s]
            scales[i] = volume["scale"]
            if i:
                shifts[i - 1] = self._shift(ordered[0], volume)
                weights[i - 1] = 1 / (len(ordered) - 1)

        rng = np.random.default_rng([self.seed, epoch, index])
        choice = rng.integers(len(self.masks.accelerations))
        mask = line_mask(
            key[1], self.masks.accelerations[choice], self.masks.center_fractions[choice], rng
        )
        return {
            "parts": torch.from_numpy(parts),
            "scales": torch.from_numpy(scales),
            "shifts": torch.from_numpy(shifts),
            "weights": torch.from_numpy(weights),
            "mask": mask,
        }


class StepSampler(Sampler):
    """Batches for all remaining steps of a run, so workers stay alive between epochs.

    The order of an epoch depends only on (seed, epoch). Starting at step n gives
    exactly the batches an uninterrupted run would see from step n on.
    """

    def __init__(self, size: int, batch_size: int, seed: int, start: int, stop: int):
        if size < batch_size:
            raise ValueError("fewer samples than one batch")
        self.size, self.batch_size, self.seed = size, batch_size, seed
        self.start, self.stop = start, stop

    def __len__(self) -> int:
        return max(0, self.stop - self.start)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        per_epoch = self.size // self.batch_size
        known, order = None, None
        for step in range(self.start, self.stop):
            epoch, position = divmod(step, per_epoch)
            if epoch != known:
                # The extra 1 keeps this stream apart from the mask streams.
                order = np.random.default_rng([self.seed, epoch, 0, 1]).permutation(self.size)
                known = epoch
            chosen = order[position * self.batch_size : (position + 1) * self.batch_size]
            yield [(epoch, int(i)) for i in chosen]


@dataclass
class Batch:
    """Network inputs and target, scaled together so the target is of order one."""

    kspace: torch.Tensor
    mask: torch.Tensor
    maps: torch.Tensor
    target: torch.Tensor
    scale: torch.Tensor

    @classmethod
    def build(cls, sample: dict, device) -> Batch:
        parts = sample["parts"].to(device, non_blocking=True).float()
        scales = sample["scales"].to(device, non_blocking=True)
        shifts = sample["shifts"].to(device, non_blocking=True)
        weights = sample["weights"].to(device, non_blocking=True)
        mask = sample["mask"].to(device, non_blocking=True)

        crop = torch.view_as_complex(parts.contiguous()) * scales[:, :, None, None, None]
        kspace = torch.nn.functional.pad(crop, (COL_START, N_COLUMNS - COL_STOP))
        dy, dx = (shifts[..., i, None, None, None] for i in (0, 1))
        others = shift_kspace(kspace[:, 1:], -dy, -dx)
        images = combine(ifft2c(others), coil_maps(others, REFERENCE_MAP_WIDTH))
        reference = (images * weights[:, :, None, None]).sum(1).abs()

        scaled, maps, scale = prepare_input(kspace[:, 0] * mask[:, None, None], mask)
        return cls(scaled, mask, maps, reference / scale, scale)
