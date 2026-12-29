"""Experiment configuration. Holds no paths; see paths.py for those."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    # A misspelled key must fail loudly instead of silently using a default.
    model_config = ConfigDict(extra="forbid", frozen=True)


class UNetConfig(_Strict):
    kind: Literal["unet"]
    channels: int = Field(16, ge=4)
    pools: int = Field(4, ge=1, le=5)


class UnrolledConfig(_Strict):
    kind: Literal["unrolled"]
    cascades: int = Field(6, ge=1)
    channels: int = Field(8, ge=4)
    pools: int = Field(4, ge=1, le=5)


class MaskConfig(_Strict):
    accelerations: tuple[int, ...] = (2, 4)
    # Fully sampled centre as a fraction of acquired lines, one per acceleration.
    center_fractions: tuple[float, ...] = (0.16, 0.08)

    @model_validator(mode="after")
    def _check(self):
        if len(self.accelerations) != len(self.center_fractions):
            raise ValueError("need one center fraction per acceleration")
        for acc, frac in zip(self.accelerations, self.center_fractions, strict=True):
            if acc < 1 or not 0 < frac < 1 / acc:
                raise ValueError(f"center fraction {frac} does not fit acceleration {acc}")
        return self


class TrainConfig(_Strict):
    epochs: int = Field(30, ge=1)
    batch_size: int = Field(4, ge=1)
    lr: float = Field(1e-3, gt=0)
    loss: Literal["l1"] = "l1"
    amp: bool = True
    workers: int = Field(2, ge=0)
    max_hours: float = Field(7.5, gt=0, le=11.5)


class ExperimentConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    seed: int = Field(0, ge=0)
    model: Annotated[UNetConfig | UnrolledConfig, Field(discriminator="kind")]
    masks: MaskConfig = MaskConfig()
    train: TrainConfig = TrainConfig()

    def digest(self) -> str:
        """Short hash of every setting, identical on every machine."""
        text = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def load_config(path: str | Path, seed: int | None = None) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if seed is not None:
        raw["seed"] = seed
    return ExperimentConfig.model_validate(raw)
