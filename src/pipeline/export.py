"""Finish a pipeline run as a dataset version: the manifest and the dataset card.

The run writes the kept tiles as tile files directly (see `pipeline.run`); once every file is there, this adds what
makes the folder a version: `manifest.json` (numbered one above the version the run read, with the projects of the
tiles that were kept) and the dataset card `README.md` with this version's statistics.

Upload the folder with: uv run upload-dataset <out_dir> <message>
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.layout import (
    DATASET_REPO,
    KEY,
    SPLITS,
    Dataset,
    Manifest,
    ProjectEntry,
    add_tile_to_project,
    check_version,
    project_entry,
    write_manifest,
)


def finish_version(
    out_dir: Path, src: Dataset, steps: Sequence[str], version: float | None = None, parent: float | None = None, tag: str | None = None
) -> Manifest:
    """Write the manifest and card of the tile files in `out_dir`, made from `src` by `steps`, as `version` (default: one
    above `src`'s); `parent` is the version it is said to come from (default: `src`'s); `tag` the hub tag if it is not `v<version>`. Returns the manifest."""
    projects: dict[int, ProjectEntry] = {}
    for split in SPLITS:
        for path in sorted((out_dir / "tiles").glob(f"{split}-*.parquet")):
            table = pq.read_table(path, columns=list(KEY))
            for project_id, x, y in zip(*(table.column(k).to_pylist() for k in KEY), strict=True):
                info = src.projects[project_id]
                p = projects.setdefault(project_id, project_entry(info["name"], info["country"], info["organisation"], info["imagery_url"], info.get("weight", 1.0)))
                add_tile_to_project(p, x, y)
    version = src.version + 1 if version is None else version
    manifest = write_manifest(
        out_dir,
        projects,
        version=version,
        label=tag or f"v{version}",
        repo=DATASET_REPO,
        derived_from={"version": src.version if parent is None else parent, "steps": list(steps)},
        tag=tag,
    )
    if problems := check_version(out_dir):
        raise RuntimeError("the written version is not valid: " + "; ".join(problems))
    write_card(out_dir, manifest)
    return manifest


def write_card(hf_dir: Path, manifest: Manifest) -> None:
    """The dataset card: what the layout is, and this version's tile, project and country counts."""
    d = manifest["dataset"]
    by_country: dict[str, list[int]] = {}
    for p in manifest["projects"].values():
        c = by_country.setdefault(p["country"], [0, 0])
        c[0] += 1
        c[1] += p["tiles"]
    derived = d.get("derived_from")
    splits = [s for s in SPLITS if any(f["split"] == s for f in manifest["tile_files"])]  # a split with no files would break the card
    lines = [
        "---",
        "license:",
        "- cc-by-4.0",
        "- odbl",
        "task_categories:",
        "- image-segmentation",
        "tags:",
        "- buildings",
        "- remote-sensing",
        "- openstreetmap",
        "- openaerialmap",
        "- humanitarian",
        "pretty_name: HOT Building Segmentation",
        "configs:",
        "- config_name: default",
        "  data_files:",
        *(f"  - split: {s}\n    path: tiles/{s}-*.parquet" for s in splits),
        "---",
        "",
        "# HOT Building Segmentation",
        "",
        "Building footprints from OpenStreetMap on very high resolution imagery from OpenAerialMap, as 256 px tiles at zoom 19",
        "([hotosm/vhr-building-segmentation](https://huggingface.co/datasets/hotosm/vhr-building-segmentation), reorganised).",
        "",
        f"This is **version {d['version']}**" + (f", made from version {derived['version']} by the steps {', '.join(derived['steps'])}." if derived else ", the original data."),
        "",
        "## Layout",
        "",
        "- `manifest.json`: the version, its projects (name, country, organisation, imagery, tile count, bounding box) and the tile files.",
        "- `tiles/<split>-*.parquet`: one row per tile, in the files of its split (`train`, `validation` or `test`), sorted by",
        "  (`project_id`, `tile_x`, `tile_y`). The key is the tile's identity: the same z19 tile appears in several projects.",
        "  `image` is the picture and `labels` lists the buildings on the tile:",
        "  `osm_id`, `geometry` (WKB polygon, lon/lat, cut to the tile) and `is_clipped` (the tile border cut the building).",
        "  A building that spans several tiles is one piece per tile with the same `osm_id`.",
        *(
            [
                "- `ignore.parquet`: where the labels are likely wrong, per tile (`project_id`, `tile_x`, `tile_y`, `areas`: WKB polygon,",
                "  lon/lat, cut to the tile, with its `kind`, the probability `p` and a `weights` per loss, 255 for 1). The metadata names the",
                "  `kinds` and `channels` (interior, border, vector); training counts a pixel in an area for that share of the loss.",
            ]
            if (hf_dir / "ignore.parquet").exists()
            else []
        ),
        "",
        "## Statistics",
        "",
        f"- Tiles: {d['tiles']:,}",
        f"- Projects: {len(manifest['projects'])}",
        f"- Countries: {len(by_country)}",
        f"- Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "| Country | Projects | Tiles |",
        "|---------|----------|-------|",
        *(f"| {c} | {p} | {t:,} |" for c, (p, t) in sorted(by_country.items(), key=lambda kv: -kv[1][1])),
        "",
    ]
    (hf_dir / "README.md").write_text("\n".join(lines))
