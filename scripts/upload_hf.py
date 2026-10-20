"""Upload a dataset version (a folder written by `run-pipeline`) to DATASET_REPO.

The version becomes one commit on main that replaces the repo's files (all but .gitattributes), and the tag v<version>. A tag that already exists
is refused, unless `--replace-tag` says it should move to the new commit; earlier commits stay in the repo's history, unless `--squash` folds the whole branch into this one commit (irreversible).

Usage: uv run python scripts/upload_hf.py <folder> <message> [--replace-tag] [--squash]
"""

import argparse
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

from pipeline.layout import DATASET_REPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("message", help="commit and tag message")
    parser.add_argument("--replace-tag", action="store_true", help="move the tag if it already exists")
    parser.add_argument("--squash", action="store_true", help="drop the history: main becomes this one commit")
    args = parser.parse_args()

    manifest = json.loads((args.folder / "manifest.json").read_text())
    version = manifest["dataset"]["version"]
    tag = manifest["dataset"]["revision"]
    tile_files = [t["path"] for t in manifest["tile_files"]]
    if not tile_files:
        parser.error(f"no tile files in {args.folder}")
    api = HfApi()
    tags = {t.name for t in api.list_repo_refs(DATASET_REPO, repo_type="dataset").tags}
    if tag in tags and not args.replace_tag:
        parser.error(f"tag {tag} already exists; pass --replace-tag to move it")

    extras = [f for f in ("ignore.parquet",) if (args.folder / f).exists()]  # the areas training leaves out (pipeline.steps.missing)
    added = sorted([*tile_files, "manifest.json", "README.md", *extras])
    # everything else in the repo goes in the same commit (the .gitattributes that makes the hub store the shards stays)
    removed = sorted(f for f in api.list_repo_files(DATASET_REPO, repo_type="dataset") if f not in added and f != ".gitattributes")
    print(f"target: {DATASET_REPO} (dataset), tag {tag}")
    print(f"adding {len(added)} files, removing {len(removed)}: {removed[:8]}{' ...' if len(removed) > 8 else ''}")
    commit = api.create_commit(
        DATASET_REPO,
        [*(CommitOperationAdd(f, args.folder / f) for f in added), *(CommitOperationDelete(f) for f in removed)],
        repo_type="dataset",
        commit_message=args.message,
    )
    oid = commit.oid
    if args.squash:
        api.super_squash_history(DATASET_REPO, repo_type="dataset", branch="main")
        oid = api.list_repo_commits(DATASET_REPO, repo_type="dataset")[0].commit_id  # the squash made a new commit
    if tag in tags:
        api.delete_tag(DATASET_REPO, tag=tag, repo_type="dataset")
    api.create_tag(DATASET_REPO, tag=tag, tag_message=args.message, revision=oid, repo_type="dataset")
    print(f"uploaded version {version} as {tag}: {commit.commit_url}\ncommit {oid}: record it as `commit` in manifest.json")


if __name__ == "__main__":
    main()
