"""The records of a review: a finding to look at, and a vote on it; the files they are kept in; and what the votes on a finding come to.

A finding is a suggestion of one step of dataset-hot for one building, made once and never changed. Geometry is WKT in lon/lat, so that it does not depend on
a tile: a building that crosses a tile border is one finding, and moving it to the next tile is a change of its geometry like any other. A vote is one
reviewer's answer; the answers pile up, and the latest of each reviewer is the one that counts.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

import shapely
from pydantic import BaseModel, ConfigDict, JsonValue, model_validator
from shapely.geometry.base import BaseGeometry

# what the finding does to the labels if it is accepted; `none`: the step sees a problem and has no fix for it
Action = Literal["add", "remove", "modify", "none"]
Verdict = Literal["apply", "original", "unsure"]  # apply the change; the label of the dataset is right; no opinion


class FindingHead(BaseModel):
    """What the list of findings shows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str  # stable: the same building found again by the same step has the same id, so that earlier votes still apply
    kind: str  # why it was found: square, shift, far, empty, ...
    action: Action
    project: int
    tile_x: int  # the tile to look at it on (z19); a building may reach into the next ones
    tile_y: int
    osm_id: int | None  # the label it is about; none for a building that has no label yet
    before_wkt: str | None  # the label as it is; for `none` the area that the step doubts; missing for `add`
    after_wkt: str | None  # the label as it would be; none for `remove`
    source_version: str  # the dataset version (hub tag) that the step looked at
    score: float  # how sure the step is
    data: dict[str, JsonValue]  # what is particular to the kind: the move in px, the models that agree, ...

    @model_validator(mode="after")
    def geometry_fits_action(self) -> Self:
        """The geometry that an action has: `add` has no label to start from, `remove` and `none` have none to end with, `modify` has both."""
        has_before, has_after = {
            "add": (False, True),
            "remove": (True, False),
            "none": (True, False),
            "modify": (True, True),
        }[self.action]
        if (self.before_wkt is not None) != has_before or (self.after_wkt is not None) != has_after:
            raise ValueError(
                f"{self.id}: {self.action} {'has' if has_before else 'has no'} before_wkt and {'has' if has_after else 'has no'} after_wkt"
            )
        return self


class Finding(FindingHead):
    """A finding with what is drawn round it."""

    labels_wkt: list[str]  # the other labels near it
    models_wkt: list[str]  # the buildings that the models draw near it


class Vote(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    finding_id: str
    user: str  # the Hugging Face user name
    verdict: Verdict
    at: str
    edit_wkt: str | None = None  # the label as the reviewer drew it, instead of `after_wkt`; only with `apply`

    @model_validator(mode="after")
    def edit_only_with_apply(self) -> Self:
        if self.edit_wkt is None:
            return self
        if self.verdict != "apply":
            raise ValueError(f"{self.finding_id}: an edit goes with apply only")
        label = shapely.from_wkt(self.edit_wkt)
        if label.geom_type not in ("Polygon", "MultiPolygon") or label.is_empty or not label.is_valid:
            raise ValueError(f"{self.finding_id}: an edit is a valid polygon")
        return self


def finding_id(version: str, kind: str, project: int, osm_id: int | None, place: BaseGeometry | None) -> str:
    """The id of a finding: the dataset version it was made on, and the label it is about, or for a building without a label, where the new one would stand
    (to about a metre). A step that is run again on the same version finds the same building under the same id, so its votes still count; on the next version,
    where the labels may have changed, the id is another and nothing is voted yet."""
    if osm_id is not None:
        return f"{version}/{kind}-{project}-{osm_id}"
    if place is None:
        raise ValueError("a finding without a label needs the geometry that it is about")
    centre = place.centroid
    return f"{version}/{kind}-{project}-{centre.x:.5f}_{centre.y:.5f}"


# ---------------------------------------------------------------- the files


def read_findings(root: Path) -> list[Finding]:
    paths = sorted((root / "findings").glob("*.jsonl"))
    return [Finding.model_validate_json(line) for path in paths for line in path.read_text().splitlines() if line]


def read_votes(root: Path) -> list[Vote]:
    paths = sorted((root / "votes").glob("*.jsonl"))
    return [Vote.model_validate_json(line) for path in paths for line in path.read_text().splitlines() if line]


def add_findings(root: Path, version: str, findings: Iterable[Finding]) -> int:
    """Add the findings of a scan of `version` to the file of that version. One whose id is there already (a step that is run again) is left as it is, with its
    votes. Returns how many were new."""
    path = root / "findings" / f"{version}.jsonl"
    have: set[str] = {Finding.model_validate_json(line).id for line in path.read_text().splitlines() if line} if path.exists() else set()
    new = [finding for finding in findings if finding.id not in have]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as file:
        file.write("".join(finding.model_dump_json() + "\n" for finding in new))
    return len(new)


# ---------------------------------------------------------------- what the votes come to
#
# What the votes on a finding come to.
#
# The latest vote of each reviewer counts. If those who have an opinion agree, a single vote is enough: the change is applied (`apply`) or the dataset's label is
# kept (`original`). If they disagree, the finding stays open, and its area stays ignored. `unsure` is no opinion: it neither helps nor blocks.
#

Outcome = Literal["apply", "original", "open"]


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    edit_wkt: str | None  # the label as the latest reviewer who accepted it drew it, if any drew it


def latest_votes(votes: Iterable[Vote]) -> dict[str, dict[str, Vote]]:
    """The latest vote of each reviewer, by finding and then by user."""
    out: defaultdict[str, dict[str, Vote]] = defaultdict(dict)
    for vote in sorted(votes, key=lambda v: v.at):
        out[vote.finding_id][vote.user] = vote
    return out


def decide(votes: Iterable[Vote]) -> dict[str, Decision]:
    """The decision on every finding that has a vote."""
    out: dict[str, Decision] = {}
    for finding_id, by_user in latest_votes(votes).items():
        accepted = [v for v in by_user.values() if v.verdict == "apply"]
        kept = [v for v in by_user.values() if v.verdict == "original"]
        if accepted and not kept:
            edits = [v.edit_wkt for v in accepted if v.edit_wkt is not None]  # in the order of the votes
            out[finding_id] = Decision("apply", edits[-1] if edits else None)
        elif kept and not accepted:
            out[finding_id] = Decision("original", None)
        else:
            out[finding_id] = Decision("open", None)
    return out
