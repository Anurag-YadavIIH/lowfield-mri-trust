"""Render a Kaggle batch job at the current commit, and push it only with --push.

    python kaggle/push.py check --owner <kaggle-user>          # render only
    python kaggle/push.py check --owner <kaggle-user> --push   # upload and run

The Kaggle CLI reads its own credentials. This script never opens them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PROTOCOL_TAG = "protocol-v1"
ACCELERATOR = "NvidiaTeslaT4"  # listed by the Kaggle CLI docs as "GPU T4 x2"


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def published_commit() -> tuple[str, str]:
    """The commit Kaggle will run. It must be committed and already on the remote."""
    if git("status", "--porcelain"):
        raise SystemExit("commit your changes first: Kaggle runs a fixed commit")
    commit = git("rev-parse", "HEAD")
    if "origin" not in git("remote").split():
        raise SystemExit("no 'origin' remote yet: Kaggle needs a public repo to clone")
    if not git("branch", "-r", "--contains", commit):
        raise SystemExit(f"commit {commit[:10]} is not on the remote yet")
    url = git("remote", "get-url", "origin")
    if "@" in url.split("//")[-1].split("/")[0] and not url.startswith("git@"):
        raise SystemExit("the remote URL contains credentials; remove them first")
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.removeprefix("git@github.com:")
    return url, commit


def check_protocol(job_name: str) -> None:
    """Full training starts only after the evaluation protocol is fixed."""
    job = yaml.safe_load((HERE / "jobs.yaml").read_text(encoding="utf-8"))[job_name]
    if not job.get("needs_protocol"):
        return
    done = subprocess.run(
        ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", PROTOCOL_TAG, "HEAD"],
        capture_output=True,
    )
    if done.returncode != 0:
        raise SystemExit(f"{job_name} needs the {PROTOCOL_TAG} tag: approve protocol.md first")


def render(job_name: str, owner: str, repo: str, commit: str, out: Path) -> Path:
    job = yaml.safe_load((HERE / "jobs.yaml").read_text(encoding="utf-8"))[job_name]
    notebook = json.loads((HERE / "run.ipynb").read_text(encoding="utf-8"))
    values = {
        "@@REPO@@": repo,
        "@@COMMIT@@": commit,
        '["@@COMMANDS@@"]': json.dumps(job["commands"]),
    }
    for cell in notebook["cells"]:
        for old, new in values.items():
            cell["source"] = [line.replace(old, new) for line in cell["source"]]

    slug = "lfmri-" + job_name
    metadata = {
        "id": f"{owner}/{slug}",
        "title": job["title"],
        "code_file": "run.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_internet": True,
        "enable_gpu": job["gpu"],
        "machine_shape": ACCELERATOR if job["gpu"] else "",
        "dataset_sources": [],
        "kernel_sources": [f"{owner}/{source}" for source in job["sources"]],
        "competition_sources": [],
        "model_sources": [],
    }
    folder = out / slug
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (folder / "kernel-metadata.json").write_text(json.dumps(metadata, indent=1), encoding="utf-8")
    return folder


def push_command(job_name: str, folder: Path) -> list[str]:
    job = yaml.safe_load((HERE / "jobs.yaml").read_text(encoding="utf-8"))[job_name]
    seconds = str(int(job["timeout_hours"] * 3600))
    command = ["kaggle", "kernels", "push", "-p", str(folder), "--timeout", seconds]
    return command + (["--accelerator", ACCELERATOR] if job["gpu"] else [])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--owner", required=True, help="Kaggle user name")
    parser.add_argument("--push", action="store_true", help="upload and run on Kaggle")
    args = parser.parse_args()

    check_protocol(args.job)
    repo, commit = published_commit()
    folder = render(args.job, args.owner, repo, commit, HERE / "build")
    command = push_command(args.job, folder)
    print(f"rendered {folder} at {commit[:10]}")
    if args.push:
        subprocess.run(command, check=True)
    else:
        print("not pushed. Would run:", " ".join(command))


if __name__ == "__main__":
    main()
