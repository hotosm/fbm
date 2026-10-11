"""Helpers the models share: where weights come from, and a git revision for the record."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download


@dataclass(frozen=True)
class Weights:
    path: Path
    repo: str  # a hub repo, or "unpublished" for a file on disk
    revision: str  # the commit the file was read at, or "local"
    subfolder: str = ""


def fetch(spec: str) -> Weights:
    """`spec` is a file on disk, or `hub:<org>/<repo>/<path in the repo>[@<revision>]`; hub files are downloaded and their revision is resolved to a commit."""
    if not spec.startswith("hub:"):
        return Weights(Path(spec), "unpublished", "local")
    rest, _, revision = spec[4:].partition("@")
    org, name, *path = rest.split("/")
    repo, filename = f"{org}/{name}", "/".join(path)
    commit = HfApi().model_info(repo, revision=revision or None).sha
    assert commit is not None
    return Weights(Path(hf_hub_download(repo, filename, revision=commit)), repo, commit, "/".join(path[:-1]))


def git_commit(path: Path) -> str:
    """The last commit that touched `path` (a file or folder in a git checkout), or "unknown"."""
    out = subprocess.run(["git", "-C", str(path.parent if path.is_file() else path), "log", "-1", "--format=%H", "--", str(path.resolve())], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"
