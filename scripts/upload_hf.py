"""Upload the dataset exported by `run-pipeline --full-dataset` to DATASET_REPO as a new tagged version.

Replaces the parquet shards on main (stale shards are deleted in the same commit, since shard counts can change between
runs), updates the dataset card and tags the commit with the version. Load it with
load_dataset("LundAISociety/vhr-building-segmentation", revision="<version>").

Usage: uv run python scripts/upload_hf.py <version> <message> [--export-dir outputs/<run>/hf]
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi

from inference.model import DATASET_REPO

EXPORT_DIR = Path("outputs/full_dataset/hf")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "version", help="tag for the uploaded commit, e.g. v1.1-cleaned"
    )
    parser.add_argument(
        "message", help="commit and tag message describing this version"
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=EXPORT_DIR,
        help=f"exported hf/ folder (default: {EXPORT_DIR})",
    )
    args = parser.parse_args()

    if not list((args.export_dir / "data").glob("*.parquet")):
        parser.error(
            f"no export in {args.export_dir}; run `run-pipeline --full-dataset` first"
        )
    api = HfApi()
    if args.version in {
        t.name for t in api.list_repo_refs(DATASET_REPO, repo_type="dataset").tags
    }:
        parser.error(f"version {args.version} already exists")

    commit = api.upload_folder(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        folder_path=args.export_dir,
        allow_patterns=["data/*.parquet", "README.md"],
        delete_patterns=["data/*.parquet"],
        commit_message=args.message,
    )
    api.create_tag(
        DATASET_REPO,
        tag=args.version,
        tag_message=args.message,
        revision=commit.oid,
        repo_type="dataset",
    )
    print(f"uploaded {args.version}: {commit.commit_url}")


if __name__ == "__main__":
    main()
