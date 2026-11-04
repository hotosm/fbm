"""Scan the latest dataset version with the steps (`pipeline.steps.suggestions`) and make the findings for the reviewers.

    the findings   one per building a step looks at: a building two steps (or two tiles) both find is one finding, with the higher score

Only the projects with imagery sharper than the dataset's (`sharp_projects`) are scanned: on satellite imagery neither the models nor a person can judge a label.
The projects in `SKIP` have labels that were edited by hand, and are left alone. A scan reads the predictions of 4 models from the hub, and takes a while.
"""

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor

from pydantic import JsonValue

from pipeline.base import Key
from pipeline.layout import DATASET_REPO, open_dataset
from pipeline.review.schema import Finding
from pipeline.review.suggest import Suggestion, suggestion_id, to_finding
from pipeline.review.versions import latest
from pipeline.steps.common import MODELS, AuditTile, Predictions, load_tiles, project_rows, sharp_projects
from pipeline.steps.suggestions import STEPS

TOP = 200  # the findings of one kind that a scan keeps, the surest: it is for the top of the list, not for all the steps can say
SKIP = {16913, 17589, 17592}  # their labels were edited by hand: what the steps see there is not the dataset's own doing


def project_findings(tiles: Mapping[Key, AuditTile], steps: Sequence[str], version: str, extra: Mapping[str, JsonValue]) -> list[Finding]:
    """The findings of the steps for the tiles of one project. A building that is found twice is one finding, from the suggestion with the higher score."""
    best: dict[str, Suggestion] = {}
    for name in steps:
        for suggestion in STEPS[name](tiles):
            id_ = suggestion_id(suggestion, version)
            if id_ not in best or suggestion.score > best[id_].score:
                best[id_] = suggestion
    return [to_finding(s, tiles, version, extra) for s in best.values()]


def best(findings: Sequence[Finding]) -> list[Finding]:
    """The `TOP` findings of each kind with the highest score."""
    by_kind: dict[str, list[Finding]] = {}
    for finding in findings:
        by_kind.setdefault(finding.kind, []).append(finding)
    return [f for kind in sorted(by_kind) for f in sorted(by_kind[kind], key=lambda f: (-f.score, f.id))[:TOP]]


_models: list[Predictions] | None = None  # what a worker process opened for its projects


def scan_project(dataset: str, project: int, steps: Sequence[str], version: str) -> list[Finding]:
    """The findings of one project. Runs in a worker, which reads the predictions of the models once."""
    global _models
    if _models is None:
        _models = [Predictions(name) for name in MODELS]
    ds = open_dataset(dataset)
    tiles = {tile.key: tile for tile in load_tiles(ds, _models, project_rows(ds, project))}
    info = ds.projects[project]
    return project_findings(
        tiles,
        steps,
        version,
        {"name": info["name"], "country": info["country"], "imagery_url": info["imagery_url"]},
    )


def scan(steps: Sequence[str], workers: int) -> tuple[str, list[Finding]]:
    """The version that was scanned (the latest on the hub) and the best findings of `steps` on it."""
    unknown = [name for name in steps if name not in STEPS]
    if unknown:
        raise ValueError(f"no such step: {', '.join(unknown)}; the steps are {', '.join(STEPS)}")
    version = latest()
    dataset = f"hub:{DATASET_REPO}@{version}"
    ds = open_dataset(dataset)
    sharp = sharp_projects()
    projects = sorted(
        (p for p in ds.projects if p in sharp and p not in SKIP), key=lambda p: -ds.projects[p]["tiles"]
    )  # the big ones first
    found: list[Finding] = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {p: pool.submit(scan_project, dataset, p, list(steps), version) for p in projects}
        for done, (project, future) in enumerate(futures.items(), 1):
            found += future.result()
            print(f"scan [{done}/{len(projects)}] project {project}: {len(found)} findings so far", flush=True)
    return version, best(found)
