"""Loss weights per project, from how well models' buildings agree with the project's labels.

Some projects have labels that were placed loosely, or beside the buildings instead of on them. A model trained on them
learns the outlines of the sloppy ones as well as the careful ones. The weights let the careful projects count more.

The signal is the instance score that `score-predictions` computes for every tile: the buildings of a model, matched
one to one with the labelled buildings at IoU 0.5. Over a project, from the matches of all its tiles:

    F1  = 2 tp / (2 tp + fp + fn)        how many buildings agree (the recognition quality)
    SQ  = the mean IoU of the matches    how well the outlines fit (the segmentation quality)
    PQ  = F1 * SQ                        the instance score

A model that is good, and labels that are good, give a high PQ. A low PQ can also mean a model that fails on this imagery,
so the PQ is the mean over several models of different kinds, which do not fail on the same projects.

A project with few buildings has a noisy PQ, so it is pulled towards the PQ of all projects, as if it had PRIOR_BUILDINGS
more buildings at that PQ. Then a ramp turns the PQ into weights: 1 at FULL_PQ and above, the floor at LOW_PQ and below,
linear in between. The border and the vector, which are made from the outlines, have a lower floor than the interior,
which only needs the building to be roughly where the label is:

    interior = FLOOR_INTERIOR + (1 - FLOOR_INTERIOR) * ramp
    border   = vector = FLOOR_BORDER + (1 - FLOOR_BORDER) * ramp

    uv run project-weights outputs/hub-sets/metrics/*/v0.2.parquet --manifest build/v2/manifest.json --out src/training/project_weights.json
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LOW_PQ = 0.10  # at and below this the weights are at their floor
FULL_PQ = 0.30  # at and above this the weights are 1; the median project is at 0.41
PRIOR_BUILDINGS = 30  # buildings' worth of the mean PQ that every project starts with
FLOOR_INTERIOR = 0.5
FLOOR_BORDER = 0.2


@dataclass(frozen=True)
class Counts:
    """What the matches of one model add up to over one project."""

    tiles: int
    tp: int
    fp: int
    fn: int
    iou_sum: float  # the sum of the IoU of the matches

    @property
    def buildings(self) -> int:
        """Labelled buildings."""
        return self.tp + self.fn

    @property
    def f1(self) -> float:
        return 2 * self.tp / max(2 * self.tp + self.fp + self.fn, 1)

    @property
    def sq(self) -> float:
        return self.iou_sum / max(self.tp, 1)

    @property
    def pq(self) -> float:
        return self.f1 * self.sq


def read_counts(path: Path) -> dict[int, Counts]:
    """The counts of every project in a metrics file of `score-predictions` (`metrics/<prediction set>/<version>.parquet`)."""
    table = pq.read_table(path, columns=["project_id", "sq", "polymetrics"])
    matches = table["polymetrics"].combine_chunks()
    tp, fp, fn = (_numbers(matches.field(name)) for name in ("tp", "fp", "fn"))
    iou_sum = _numbers(table["sq"].combine_chunks()) * tp  # the tile's mean IoU over its matches, times the matches
    projects = _numbers(table["project_id"].combine_chunks()).astype(int)
    ids, group = np.unique(projects, return_inverse=True)
    total = {
        name: np.bincount(group, weights=values, minlength=len(ids))
        for name, values in (("tp", tp), ("fp", fp), ("fn", fn), ("iou", iou_sum))
    }
    tiles = np.bincount(group, minlength=len(ids))
    return {
        int(project): Counts(int(tiles[i]), int(total["tp"][i]), int(total["fp"][i]), int(total["fn"][i]), float(total["iou"][i]))
        for i, project in enumerate(ids)
    }


def _numbers(array: pa.Array) -> np.ndarray:
    """A numeric Arrow array as floats, a missing value (a tile without matches) or a NaN as 0."""
    return np.nan_to_num(pc.fill_null(array, 0).to_numpy(zero_copy_only=False).astype(float), nan=0.0)


@dataclass(frozen=True)
class Score:
    """A project's instance score over the models, and the buildings it rests on."""

    pq: float
    f1: float
    sq: float
    buildings: int
    tiles: int


def instance_scores(per_model: list[dict[int, Counts]]) -> dict[int, Score]:
    """The mean over the models of each project's PQ, F1 and SQ. The models have to be scored on the same projects."""
    for model in per_model[1:]:
        if model.keys() != per_model[0].keys():
            raise ValueError("the metrics files are not of the same projects: score the models on the same dataset version")
    scores = {}
    for project, first in per_model[0].items():
        counts = [model[project] for model in per_model]
        scores[project] = Score(
            pq=float(np.mean([c.pq for c in counts])),
            f1=float(np.mean([c.f1 for c in counts])),
            sq=float(np.mean([c.sq for c in counts])),
            buildings=first.buildings,
            tiles=first.tiles,
        )
    return scores


def shrunk(scores: dict[int, Score]) -> dict[int, float]:
    """Each project's PQ pulled towards the mean PQ of all buildings, the more so the fewer buildings it has."""
    buildings = np.array([s.buildings for s in scores.values()], float)
    prior = float(np.average([s.pq for s in scores.values()], weights=np.maximum(buildings, 1)))
    return {p: (s.buildings * s.pq + PRIOR_BUILDINGS * prior) / (s.buildings + PRIOR_BUILDINGS) for p, s in scores.items()}


def ramp(pq_score: float) -> float:
    """0 at LOW_PQ and below, 1 at FULL_PQ and above."""
    return min(max((pq_score - LOW_PQ) / (FULL_PQ - LOW_PQ), 0.0), 1.0)


def weights_for(pq_score: float) -> dict[str, float]:
    """The loss weights of the interior, the border and the vector for a project with this (shrunk) PQ."""
    r = ramp(pq_score)
    border = FLOOR_BORDER + (1 - FLOOR_BORDER) * r
    return {"interior": round(FLOOR_INTERIOR + (1 - FLOOR_INTERIOR) * r, 3), "border": round(border, 3), "vector": round(border, 3)}


def build(per_model: list[dict[int, Counts]], projects: dict[str, dict[str, Any]], sources: list[str]) -> dict[str, Any]:
    """The contents of project_weights.json: the settings, and for each project its score and weights."""
    scores = instance_scores(per_model)
    if unknown := sorted(str(project) for project in scores if str(project) not in projects):
        raise ValueError(f"projects {', '.join(unknown)} of the metrics are not in the manifest: it is of another dataset version")
    pulled = shrunk(scores)
    return {
        "sources": sources,
        "heuristic": {
            "low_pq": LOW_PQ,
            "full_pq": FULL_PQ,
            "prior_buildings": PRIOR_BUILDINGS,
            "floor_interior": FLOOR_INTERIOR,
            "floor_border": FLOOR_BORDER,
        },  # fmt: skip
        "projects": {
            str(project): {
                "name": projects[str(project)]["name"],
                "country": projects[str(project)]["country"],
                "tiles": s.tiles,
                "buildings": s.buildings,
                "f1": round(s.f1, 3),
                "sq": round(s.sq, 3),
                "pq": round(s.pq, 3),
                "pq_shrunk": round(pulled[project], 3),
                "weights": weights_for(pulled[project]),
            }
            for project, s in sorted(scores.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("metrics", nargs="+", type=Path, help="metrics files of several models on the same dataset version")
    parser.add_argument("--manifest", type=Path, required=True, help="manifest.json of that dataset version, for the names of the projects")
    parser.add_argument("--out", type=Path, default=Path("src/training/project_weights.json"))
    args = parser.parse_args()
    projects = json.loads(args.manifest.read_text())["projects"]
    result = build([read_counts(path) for path in args.metrics], projects, [str(path) for path in args.metrics])
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    weights = [p["weights"]["border"] for p in result["projects"].values()]
    print(f"{len(weights)} projects, {sum(w < 1 for w in weights)} with a border weight below 1, written to {args.out}")


if __name__ == "__main__":
    main()
