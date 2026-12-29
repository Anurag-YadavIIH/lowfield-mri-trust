"""Train on two subjects, kill the process part-way, resume, and score the result.

    python scripts/smoke_train.py configs/unet.yaml --shards data/shards_local --epochs 40

This checks that a model can learn and that a killed run continues. It is not a
result: the scored training subjects were seen in training, and two subjects are
far too few for the validation scores to mean much.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from lfmri.baselines import compressed_sensing, zero_filled
from lfmri.config import load_config, resolve_paths
from lfmri.data.shards import Shards
from lfmri.models import build_model, reconstruct
from lfmri.train import train
from lfmri.train.checkpoint import load_torch
from lfmri.train.validate import Validator

ROOT = Path(__file__).resolve().parents[1]
CS_WEIGHT = 0.016  # best or nearly best for every contrast and acceleration on Val-A


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--shards", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--subjects", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    config = load_config(args.config, seed=args.seed)
    config = config.model_copy(
        update={
            "name": f"smoke-{config.name}",
            "train": config.train.model_copy(update={"epochs": args.epochs}),
        }
    )
    run_dir = resolve_paths(repo_root=ROOT).out_root / config.name / f"seed{config.seed}"
    shards = Shards(args.shards)
    studies = sorted({s for s, _ in shards.groups("train")})[: args.subjects]

    if args.child:
        train(
            config,
            args.shards,
            run_dir,
            workers=0,
            train_studies=studies,
            log=lambda text: print(text, flush=True),
        )
        return

    shutil.rmtree(run_dir, ignore_errors=True)
    command = [sys.executable, __file__, *sys.argv[1:], "--child"]
    child = subprocess.Popen(command)
    while child.poll() is None and not (run_dir / "last.pt").is_file():
        time.sleep(1)
    time.sleep(8)  # well inside the next epoch
    if child.poll() is not None:
        raise SystemExit("the first run ended before it could be killed")
    # The venv launcher on Windows starts the real interpreter as a child process.
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(child.pid)], capture_output=True)
    child.kill()
    child.wait()
    print("--- killed, now resuming", flush=True)
    subprocess.run(command, check=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(config.model, config.train.amp).to(device).eval()
    model.load_state_dict(load_torch(run_dir / "last.pt", device)["model"])
    for title, split, chosen in (("training", "train", studies), ("validation", "val_a", None)):
        validator = Validator(shards, config.masks, device, chosen, split)
        scores = {
            "zero-filled": validator.score(zero_filled),
            "cs": validator.score(lambda k, m: compressed_sensing(k, m, CS_WEIGHT)),
            config.model.kind: validator.score(lambda k, m: reconstruct(model, k, m)),
        }
        print(f"{title} subjects, head PSNR (dB): " + ", ".join(scores))
        for cell in scores["cs"]:
            if cell.startswith("psnr_head") or cell == "score":
                label = "mean" if cell == "score" else cell.removeprefix("psnr_head/")
                print(f"  {label:10}", "  ".join(f"{s[cell]:.2f}" for s in scores.values()))


if __name__ == "__main__":
    main()
