"""The loss weights of the projects: the `weight` of each project in the dataset's manifest.json, one number for the project's samples."""

import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # its signature is partly untyped
from huggingface_hub.errors import EntryNotFoundError

if TYPE_CHECKING:
    from .config import Config

type Weights = tuple[float, float, float]  # interior, border, vector

NEUTRAL: Weights = (1.0, 1.0, 1.0)  # a project that counts in full
MANIFEST = "manifest.json"


def load_project_weights(cfg: "Config") -> dict[int, Weights]:
    """The weights of the projects that count for less, by project id, from the manifest of the dataset (a folder, or a hub repo at the revision).
    A dataset without a manifest has none. A manifest without weights (a version before v1.0) has none either, and says so: every project counts in full."""
    local = Path(cfg.dataset)
    if local.is_dir():
        path = local / MANIFEST
        if not path.exists():
            return {}
    else:
        try:
            path = Path(hf_hub_download(cfg.dataset, MANIFEST, repo_type="dataset", revision=cfg.revision, cache_dir=str(cfg.work / "hf")))
        except EntryNotFoundError:
            return {}
    projects = json.loads(path.read_text())["projects"]
    if not any("weight" in p for p in projects.values()):
        warnings.warn(
            f"the manifest of {cfg.dataset} has no project weights (a version before v1.0): every project counts in full", stacklevel=2
        )
    return {int(project): (p["weight"], p["weight"], p["weight"]) for project, p in projects.items() if p.get("weight", 1.0) != 1.0}
