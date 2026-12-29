"""The training loop. One process trains one model on one GPU.

The whole state of a run is (weights, optimizer, scaler, step). Data order and
masks follow from (seed, epoch, index), so a resumed run continues exactly where
the interrupted one stopped, also in the middle of an epoch.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..config.schema import ExperimentConfig
from ..data.shards import Batch, Shards, StepSampler, TrainSlices
from ..models import build_model, reconstruct
from .checkpoint import find_resume, load_torch, save_json, save_torch
from .validate import Validator

WARMUP_STEPS = 500
FINAL_LR = 0.01  # share of the peak learning rate left at the end
CLIP_NORM = 1.0
SAVE_EVERY_S = 600.0
CHECK_EVERY = 50  # steps between reading the loss, which makes the GPU wait


@dataclass
class Result:
    finished: bool
    step: int
    history: list[dict]


def learning_rate(step: int, total: int, peak: float) -> float:
    """Linear warm-up, then a cosine down to FINAL_LR of the peak."""
    warmup = min(WARMUP_STEPS, max(1, total // 10))
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (FINAL_LR + (1 - FINAL_LR) * 0.5 * (1 + math.cos(math.pi * progress)))


def train(
    config: ExperimentConfig,
    data_root: Path,
    run_dir: Path,
    *,
    resume_from: Path | None = None,
    device: str | None = None,
    workers: int | None = None,
    train_studies: list[str] | None = None,
    val_studies: list[str] | None = None,
    stop_after: int | None = None,
    started: float | None = None,
    log=print,
) -> Result:
    """Train until the last epoch, the time guard, or `stop_after` steps in this call.

    `started` is when the session began, so that set-up time counts towards the guard.
    """
    started = time.monotonic() if started is None else started
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    on_gpu = torch.device(device).type == "cuda"
    workers = config.train.workers if workers is None else workers
    torch.backends.cudnn.benchmark = True

    shards = Shards(data_root)
    dataset = TrainSlices(shards, config.masks, config.seed, train_studies)
    validator = Validator(shards, config.masks, device, val_studies)
    per_epoch = len(dataset) // config.train.batch_size
    total = per_epoch * config.train.epochs

    torch.manual_seed(config.seed)
    amp = config.train.amp and on_gpu
    model = build_model(config.model, amp).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr)
    scaler = torch.amp.GradScaler(device, enabled=amp)

    # Everything that must match for a resume to be the same experiment.
    identity = {"digest": config.digest(), "slices": len(dataset)}
    step, history, best = 0, [], -math.inf
    epoch_sum = {"loss": 0.0, "steps": 0, "wait_s": 0.0, "time_s": 0.0}
    found = find_resume(run_dir, resume_from)
    if found:
        state = load_torch(found, device)
        if state["identity"] != identity:
            raise ValueError(f"{found} belongs to another experiment: {state['identity']}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step, history, best = state["step"], state["history"], state["best"]
        epoch_sum = state["epoch_sum"]
        if found.parent != run_dir and (found.parent / "best.pt").is_file():
            save_torch(run_dir / "best.pt", load_torch(found.parent / "best.pt"))
        log(f"resumed {found} at step {step}/{total}")
    save_json(run_dir / "config.json", config.model_dump(mode="json") | identity)

    def save() -> None:
        save_torch(
            run_dir / "last.pt",
            {
                "identity": identity,
                "step": step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "history": history,
                "best": best,
                "epoch_sum": epoch_sum,
            },
        )

    stop = total if stop_after is None else min(total, step + stop_after)
    sampler = StepSampler(len(dataset), config.train.batch_size, config.seed, step, stop)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=on_gpu,
        prefetch_factor=4 if workers else None,
    )
    parameters = sum(p.numel() for p in model.parameters())
    log(f"{config.name} seed {config.seed}: {parameters:,} parameters, {per_epoch} steps/epoch")

    model.train()
    saved = time.monotonic()
    pending: list[torch.Tensor] = []
    out_of_time = False

    def collect() -> None:
        """Read the pending losses. A broken run must stop, not burn GPU quota."""
        if pending:
            values = torch.stack(pending).double()
            pending.clear()
            if not torch.isfinite(values).all():
                raise FloatingPointError(f"loss is not finite near step {step}")
            epoch_sum["loss"] += float(values.sum())

    mark = time.monotonic()
    for sample in loader:
        epoch_sum["wait_s"] += time.monotonic() - mark
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, total, config.train.lr)
        with torch.no_grad():
            batch = Batch.build(sample, device)
        loss = (model(batch.kspace, batch.mask, batch.maps) - batch.target).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        epoch_sum["steps"] += 1
        pending.append(loss.detach())
        if len(pending) >= CHECK_EVERY or step % per_epoch == 0 or step == stop:
            collect()
        epoch_sum["time_s"] += time.monotonic() - mark

        if step % per_epoch == 0:
            model.eval()
            begun = time.monotonic()
            scores = validator.score(lambda k, m: reconstruct(model, k, m))
            model.train()
            row = {
                "epoch": step // per_epoch,
                "loss": epoch_sum["loss"] / epoch_sum["steps"],
                "slices_per_s": epoch_sum["steps"] * config.train.batch_size / epoch_sum["time_s"],
                "data_wait": epoch_sum["wait_s"] / epoch_sum["time_s"],
                "val_s": time.monotonic() - begun,
            }
            history.append({k: round(v, 5) for k, v in (row | scores).items()})
            epoch_sum = dict.fromkeys(epoch_sum, 0.0) | {"steps": 0}
            if scores["score"] > best:
                best = scores["score"]
                save_torch(
                    run_dir / "best.pt",
                    {"identity": identity, "step": step, "model": model.state_dict()},
                )
            save()
            save_json(run_dir / "history.json", history)
            saved = time.monotonic()
            log(
                f"epoch {row['epoch']}/{config.train.epochs} loss {row['loss']:.4f} "
                f"val {scores['score']:.2f} dB (best {best:.2f}) "
                f"{row['slices_per_s']:.1f} slices/s, data wait {row['data_wait']:.0%}"
            )
        if time.monotonic() - started > config.train.max_hours * 3600:
            out_of_time = True
            break
        if time.monotonic() - saved > SAVE_EVERY_S:
            collect()
            save()
            saved = time.monotonic()
        mark = time.monotonic()

    collect()
    save()
    finished = step >= total
    reason = "finished" if finished else "time guard" if out_of_time else "asked to stop"
    log(f"stopped at step {step}/{total}: {reason}")
    return Result(finished, step, history)
