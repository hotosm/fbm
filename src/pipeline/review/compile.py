"""Compile the next dataset version from a version and the reviews of it.

    uv run compile-dataset

It starts from the latest version on the hub and writes the next one to `build/`. The reviews are read from the hub too (`review/`: `hot-review push` puts yours
there), so push your votes first. Only the findings made on the latest version count (`source_version`): a finding of another version was made on labels that
may have changed since. What the votes (`decide` in `pipeline.review.schema`) come to decides each finding:
  apply     the change is made (add, remove or modify the label; the reviewer's drawing replaces the step's if there is one, and on a removal it
            puts the label where it was drawn instead), and nothing is ignored there
  original  the dataset's label was confirmed: nothing changes, nothing is ignored
  open      no vote, only `unsure`, or reviewers disagree: the area of the finding is ignored in training (`ignore.parquet`)
A change that cannot be made (the label is gone, or another change of this compile has it already) stays open. The votes are the log of what was decided; the version is only the tiles and `ignore.parquet`.
The steps propose and the reviewers decide: nothing is changed without a vote.
"""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from huggingface_hub import snapshot_download  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm

from pipeline.base import Building, Key
from pipeline.export import finish_version
from pipeline.ignore import FILE as IGNORE_FILE
from pipeline.ignore import Area, write_ignore
from pipeline.layout import DATASET_REPO, Dataset, Manifest, Piece, open_dataset
from pipeline.relabel import place, rewrite_labels, without
from pipeline.review.schema import Finding, Vote, decide, read_findings, read_votes
from pipeline.review.versions import latest, next_after
from pipeline.steps import calibrate
from pipeline.steps.common import Issue, to_pixels
from pipeline.steps.weights import tile_areas
from pipeline.tile import tile_x, tile_y

BUILD = Path("build")
FIRST_ID = 20_000_000_000_000  # above every id of OpenStreetMap and of the labels added by hand before


@dataclass(frozen=True)
class Resolution:
    applied: list[tuple[Finding, str | None]]  # a finding to change, and the reviewer's drawing of the label if there is one
    open: list[Finding]  # still doubted: ignored in training
    confirmed: int  # findings whose label of the dataset was confirmed
    other_version: int  # findings made on another version, which are left alone
    orphans: int  # votes on a finding that no scan made
    nothing_to_apply: int  # findings without a fix that were voted `apply`: they stay open


def resolve(findings: Sequence[Finding], votes: Sequence[Vote], version: str) -> Resolution:
    decided = decide(votes)
    applied: list[tuple[Finding, str | None]] = []
    open_: list[Finding] = []
    confirmed = nothing = 0
    here = [f for f in findings if f.source_version == version]
    for finding in here:
        decision = decided.get(finding.id)
        if decision is None or decision.outcome == "open":
            open_.append(finding)
        elif decision.outcome == "original":
            confirmed += 1
        elif finding.action == "none":
            nothing += 1
            open_.append(finding)
        else:
            applied.append((finding, decision.edit_wkt))
    return Resolution(applied, open_, confirmed, len(findings) - len(here), len(set(decided) - {f.id for f in findings}), nothing)


def apply_changes(
    tiles: Mapping[Key, Sequence[Piece]], applied: Sequence[tuple[Finding, str | None]], first_id: int
) -> tuple[dict[Key, list[Piece]], list[Finding], list[Finding]]:
    """The tiles (key -> pieces) with the changes made, the findings that were made, and those that could not be: a label that is gone, or one that an
    earlier change has taken (two findings of one label: the first counts, the other stays open)."""
    current = {key: list(pieces) for key, pieces in tiles.items()}
    present = {piece["osm_id"] for pieces in current.values() for piece in pieces}
    taken: set[int] = set()
    made: list[Finding] = []
    failed: list[Finding] = []
    next_id = first_id
    for finding, edit in applied:
        osm_id = finding.osm_id
        if finding.action != "add":
            if osm_id is None or osm_id not in present or osm_id in taken:
                failed.append(finding)
                continue
            taken.add(osm_id)
            current = without(current, {osm_id})
        after = (
            edit if edit is not None else finding.after_wkt
        )  # a removal has none of its own: only a drawing of the reviewer's, which moves the label
        if after is not None:
            if osm_id is None:  # an addition: a new label
                osm_id, next_id = next_id, next_id + 1
            place(current, finding.project, Building(osm_id, shapely.from_wkt(after)))
        made.append(finding)
    return current, made, failed


def ignore_areas(findings: Sequence[Finding], keys: set[Key]) -> dict[Key, list[Area]]:
    """The areas to ignore for the open findings, by tile: a finding's area is its label as it is and as it would be, cut to each tile it reaches."""
    issues: defaultdict[Key, list[Issue]] = defaultdict(list)
    for finding in findings:
        geometry = shapely.union_all([shapely.make_valid(shapely.from_wkt(w)) for w in (finding.before_wkt, finding.after_wkt) if w is not None])  # a drawn or a predicted outline may be self-touching
        west, south, east, north = geometry.bounds
        confidence = calibrate.confidence(finding.score)
        for x in range(tile_x(west), tile_x(east) + 1):
            for y in range(tile_y(north), tile_y(south) + 1):
                key = (finding.project, x, y)
                if key in keys:
                    issues[key].append(Issue(finding.kind, key, to_pixels(geometry, key), confidence, {"raw": finding.score}))
    return {key: tile_areas(key, found) for key, found in issues.items()}


def max_label_id(ds: Dataset) -> int:
    best = 0
    for file in ds.files:
        labels = pq.read_table(ds.file(file["path"]), columns=["labels"]).column("labels")
        ids = pc.struct_field(pc.list_flatten(labels), "osm_id")
        if len(ids):
            best = max(best, int(pc.max(ids).as_py()))
    return best


def run(source: str, version: str, review: Path, build: Path, tag: str) -> Manifest:
    """Write `build/<tag>`: the dataset `source` (a folder, or `hub:<repo>@<version>`), which is version `version`, with the reviews applied. Returns its manifest."""
    out = build / tag
    if out.exists():
        raise FileExistsError(f"{out} exists already: a version is written once")  # an older build of that name is not written over
    ds = open_dataset(source)
    findings, votes = read_findings(review), read_votes(review)
    resolution = resolve(findings, votes, version)
    keys = [tuple(k) for k in zip(*(ds.keys.column(c).to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True)]
    index: dict[Key, int] = {(k[0], k[1], k[2]): i for i, k in enumerate(keys)}

    projects = {finding.project for finding, _ in resolution.applied}
    rows = sorted(i for key, i in index.items() if key[0] in projects)
    before = {(r["project_id"], r["tile_x"], r["tile_y"]): list(r["labels"]) for r in ds.rows(rows)}
    first_id = max(FIRST_ID, max_label_id(ds) + 1) if any(f.action == "add" for f, _ in resolution.applied) else FIRST_ID
    after, made, failed = apply_changes(before, resolution.applied, first_id)
    open_findings = [*resolution.open, *failed]
    changed = sorted(index[key] for key in after if after[key] != before[key])

    rewrite_labels(ds, changed, after, out)
    areas = ignore_areas(open_findings, set(index))
    write_ignore(out / IGNORE_FILE, areas, sorted({a.kind for tile in areas.values() for a in tile}))
    came_from = ds.manifest["dataset"].get("derived_from", {"version": ds.version, "steps": []})
    manifest = finish_version(out, ds, [*came_from["steps"], "review"], ds.version, came_from["version"], tag)
    print(
        f"wrote {tag} to {out}: {len(made)} changes ({len(changed)} tiles), {resolution.confirmed} confirmed, {len(open_findings)} still open"
        f" ({len(failed)} could not be made), {resolution.other_version} findings of other versions left alone, {resolution.orphans} votes without a finding,"
        f" {resolution.nothing_to_apply} accepted but with nothing to apply"
    )
    return manifest


def main() -> None:
    version = latest()
    review = Path(snapshot_download(DATASET_REPO, repo_type="dataset", allow_patterns=["review/**"])) / "review"
    run(f"hub:{DATASET_REPO}@{version}", version, review, BUILD, next_after(version))


if __name__ == "__main__":
    main()
