"""Measure training speed, GPU memory and data loading for one model.

    python scripts/time_training.py configs/unet.yaml
    python scripts/time_training.py configs/unrolled.yaml --steps 100 --workers 2

Prints how many epochs of the full training set fit in 7 hours at this speed. Only
numbers measured on the training GPU, with both GPUs busy, should set the epochs.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lfmri.config import load_config, resolve_paths
from lfmri.data.shards import Batch, Shards, StepSampler, TrainSlices
from lfmri.models import build_model

FULL_EPOCH = 18_432  # slices from all 128 training subjects
WARM = 10  # steps left out of the timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--shards", help="folder with manifest.json, if not the data root")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    root = args.shards or resolve_paths(repo_root=Path(__file__).resolve().parents[1]).data_root
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = config.train.amp and not args.no_amp and device == "cuda"
    size = config.train.batch_size
    dataset = TrainSlices(Shards(root), config.masks, config.seed)
    workers = config.train.workers if args.workers is None else args.workers
    loader = DataLoader(
        dataset,
        batch_sampler=StepSampler(len(dataset), size, config.seed, 0, WARM + args.steps),
        num_workers=workers,
        pin_memory=device == "cuda",
    )
    model = build_model(config.model, amp).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.lr)
    scaler = torch.amp.GradScaler(device, enabled=amp)

    def sync() -> float:
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    wait = build = learn = 0.0
    start = mark = sync()
    for i, sample in enumerate(loader):
        if i == WARM:
            wait = build = learn = 0.0
            start = mark = sync()
        t0 = time.perf_counter()
        with torch.no_grad():
            batch = Batch.build(sample, device)
        t1 = sync()
        loss = (model(batch.kspace, batch.mask, batch.maps) - batch.target).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        t2 = sync()
        wait, build, learn = wait + t0 - mark, build + t1 - t0, learn + t2 - t1
        mark = t2
    total = mark - start
    speed = args.steps * size / total
    memory = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(
        f"{config.name} on {name}, amp {amp}, {workers} workers: {speed:.1f} slices/s, "
        f"data wait {wait / total:.0%}, preparing {build / total:.0%}, "
        f"network {learn / total:.0%}, {memory:.2f} GB"
    )
    print(f"epochs of {FULL_EPOCH:,} slices in 7 h: {7 * 3600 * speed / FULL_EPOCH:.1f}")


if __name__ == "__main__":
    main()
