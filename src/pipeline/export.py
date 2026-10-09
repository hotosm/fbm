"""Turn pipeline outputs into the next version of the dataset, ready to upload.

The tiles kept by the pipeline (`labels.jsonl` of each split) are written with their final labels, in the layout
described in `pipeline.layout`; everything else about a tile (key, split, image) is copied unchanged. A tile whose
labels the steps did not change keeps its stored buildings exactly; one that was changed is rebuilt from the steps'
GeoJSON and cut to its tile again, since a shift can move a building across the tile border.

Written to `hf_dir`:
  manifest.json, tiles/part-*.parquet   the new version, numbered one above the version it was made from
  README.md                             the dataset card with this version's statistics

Upload with: uv run python scripts/upload_hf.py <hf_dir> <message>
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from inference.model import DATASET_REPO
from pipeline.dataset import dataset
from pipeline.layout import (
    SPLITS,
    Dataset,
    add_tile_to_project,
    build_table,
    buildings_from_geojson,
    check_version,
    geojson_from_buildings,
    project_entry,
    write_version,
)


def _kept_labels(out_dir: Path) -> dict[tuple[int, int, int], dict]:
    """Final labels of every kept tile of every split, by tile key."""
    kept = {}
    for split in SPLITS:
        with (out_dir / split / "labels.jsonl").open() as f:
            for row in map(json.loads, f):
                kept[(row["project_id"], row["tile_x"], row["tile_y"])] = row["geojson"]
    return kept


def export_version(out_dir: Path, hf_dir: Path, steps: list[str], source: str | None = None) -> dict[str, Any]:
    """Write the dataset version made by the pipeline run in `out_dir`; returns its manifest."""
    src: Dataset = dataset(source)
    kept = _kept_labels(out_dir)
    rows, projects = [], {}
    for row in src.rows(range(len(src))):
        key = (row["project_id"], row["tile_x"], row["tile_y"])
        if key not in kept:
            continue
        # a tile the steps left alone keeps its stored pieces bit for bit
        if json.loads(json.dumps(kept[key])) != geojson_from_buildings(row["labels"]):
            row = {**row, "labels": buildings_from_geojson(kept[key], row["tile_x"], row["tile_y"])}
        rows.append(row)
        info = src.projects[row["project_id"]]
        p = projects.setdefault(row["project_id"], project_entry(info["name"], info["country"], info["organisation"], info["imagery_url"]))
        add_tile_to_project(p, row["tile_x"], row["tile_y"])
    version = src.version + 1
    manifest = write_version(
        build_table(rows),
        projects,
        hf_dir,
        version=version,
        label=f"v{version} (cleaned: {', '.join(steps)})",
        repo=DATASET_REPO,
        derived_from={"version": src.version, "steps": steps},
    )
    if problems := check_version(hf_dir):
        raise RuntimeError("the written version is not valid: " + "; ".join(problems))
    write_card(hf_dir, manifest)
    return manifest


def write_card(hf_dir: Path, manifest: dict[str, Any]) -> None:
    """The dataset card: what the layout is, and this version's tile, project and country counts."""
    d = manifest["dataset"]
    by_country: dict[str, list[int]] = {}
    for p in manifest["projects"].values():
        c = by_country.setdefault(p["country"], [0, 0])
        c[0] += 1
        c[1] += p["tiles"]
    derived = d.get("derived_from")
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
        "  - split: train",
        "    path: tiles/part-*.parquet",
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
        "- `tiles/part-*.parquet`: one row per tile, sorted by (`project_id`, `tile_x`, `tile_y`). The key is the tile's identity:",
        "  the same z19 tile appears in several projects. `split` is `train`, `validation` or `test`.",
        "  `image` holds the picture, `image_format` says how it is encoded, and `labels` lists the buildings on the tile:",
        "  `osm_id`, `geometry` (WKB polygon, lon/lat, cut to the tile) and `is_clipped` (the tile border cut the building).",
        "  A building that spans several tiles is one piece per tile with the same `osm_id`.",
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
