"""The versions of the dataset on the hub: which is the latest, which comes next. A scan and a compile always start from the latest."""

import re

from huggingface_hub import list_repo_refs

from pipeline.layout import DATASET_REPO

TAG = re.compile(r"v(\d+(?:\.\d+)+)")  # v1.0, v1.0.35; a tag of another kind is not a version


def number(tag: str) -> tuple[int, ...]:
    match = TAG.fullmatch(tag)
    if match is None:
        raise ValueError(f"{tag} is not a version")
    return tuple(int(part) for part in match.group(1).split("."))


def latest_of(tags: list[str]) -> str:
    versions = [tag for tag in tags if TAG.fullmatch(tag)]
    if not versions:
        raise ValueError("the dataset has no versions on the hub")
    return max(versions, key=number)


def latest() -> str:
    """The newest version tag of the dataset on the hub."""
    return latest_of([ref.name for ref in list_repo_refs(DATASET_REPO, repo_type="dataset").tags])


def next_after(tag: str) -> str:
    """The version after `tag`: v1.0 is followed by v1.0.1, and v1.0.35 by v1.0.36."""
    parts = list(number(tag))
    return "v" + ".".join(map(str, [*parts, 1] if len(parts) == 2 else [*parts[:-1], parts[-1] + 1]))
