"""Command line entry point: lfmri <command>."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config, resolve_paths


def _repo_root() -> Path | None:
    for folder in (Path.cwd(), *Path(__file__).resolve().parents):
        if (folder / "pyproject.toml").is_file() and (folder / "configs").is_dir():
            return folder
    return None


def _paths(args):
    return resolve_paths(args.data_root, args.out_root, repo_root=_repo_root())


def cmd_paths(args) -> None:
    paths = _paths(args)
    print(f"data: {paths.data_root}  (from {paths.data_source})")
    print(f"out:  {paths.out_root}  (from {paths.out_source})")


def cmd_config(args) -> None:
    config = load_config(args.file, seed=args.seed)
    print(json.dumps(config.model_dump(mode="json"), indent=2))
    print("digest:", config.digest())


def cmd_download(args) -> None:
    from .data.zenodo import ARCHIVES, download

    print(download(ARCHIVES[args.subset], _paths(args).data_root / "zips"))


def cmd_repack(args) -> None:
    from .data.repack import repack

    files = sorted(Path(args.source).rglob("*.h5"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        raise SystemExit(f"no H5 files under {args.source}")
    manifest = repack(files, Path(args.dest))
    print(f"{len(manifest['volumes'])} volumes in {len(manifest['shards'])} shards")


def cmd_prepare(args) -> None:
    """Download train and val, repack both, and keep only the shards."""
    import zipfile

    from .data.repack import repack
    from .data.zenodo import ARCHIVES, download, extract_members

    work = Path(args.work)
    for subset in ("train", "val"):
        archive = download(ARCHIVES[subset], work / "zips")
        with zipfile.ZipFile(archive) as zf:
            names = [n for n in zf.namelist() if n.endswith(".h5")]
            extract_members(zf, names, work / "h5")
        archive.unlink()
    manifest = repack(sorted((work / "h5").glob("*.h5")), Path(args.dest))
    print(f"{len(manifest['volumes'])} volumes in {len(manifest['shards'])} shards")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="lfmri")
    parser.add_argument("--data-root")
    parser.add_argument("--out-root")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("paths", help="show where data and outputs live").set_defaults(run=cmd_paths)

    p = sub.add_parser("config", help="validate an experiment file and print its digest")
    p.add_argument("file")
    p.add_argument("--seed", type=int)
    p.set_defaults(run=cmd_config)

    p = sub.add_parser("download", help="download an M4Raw archive and verify its MD5")
    p.add_argument("subset", choices=["train", "val", "test", "motion"])
    p.set_defaults(run=cmd_download)

    p = sub.add_parser("repack", help="write training shards from train/val H5 files")
    p.add_argument("source")
    p.add_argument("dest")
    p.add_argument("--limit", type=int)
    p.set_defaults(run=cmd_repack)

    p = sub.add_parser("prepare", help="download, repack and clean up train and val (Kaggle)")
    p.add_argument("--work", required=True)
    p.add_argument("--dest", required=True)
    p.set_defaults(run=cmd_prepare)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
