"""Turn pipeline outputs into a copy of the HF dataset with the cleaned labels, ready to upload.

For each split, the rows of the pinned dataset are filtered to the tiles kept by the pipeline (`labels.jsonl`), and
for tiles whose labels changed `label_geojson`, `num_buildings` and `mask` are rewritten (the mask is the labels
rasterised on the tile grid as 0/255, like the original). Every other column is copied unchanged, so the schema
matches the source dataset.

Written to `hf_dir`:
  data/<split>-XXXXX-of-YYYYY.parquet   same naming as the source repo
  README.md                             the source dataset card, with split sizes and generated stats updated

Upload with: uv run python scripts/upload_hf.py <version> <message>
"""

import io
import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from datasets import Image, load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image as PILImage
from rasterio.features import rasterize

from inference.model import DATASET_REPO, DATASET_REVISION
from pipeline.base import GeoJSON, TileMeta

SHARD_BYTES = 500_000_000  # target parquet shard size


def _mask_tiff(geojson: GeoJSON, meta: TileMeta) -> bytes:
    geoms = [
        shapely.geometry.shape(f["geometry"])
        for f in geojson["features"]
        if f.get("geometry")
    ]
    geoms = [g for g in geoms if not g.is_empty]
    mask = np.zeros((meta.height, meta.width), dtype=np.uint8)
    if geoms:
        mask = (
            rasterize(geoms, out_shape=mask.shape, transform=meta.transform).astype(
                np.uint8
            )
            * 255
        )
    buf = io.BytesIO()
    PILImage.fromarray(mask, mode="L").save(buf, format="TIFF")
    return buf.getvalue()


def export_split(split: str, labels_path: Path, hf_dir: Path) -> int:
    """Write the kept tiles of `split` with their final labels as parquet shards; return the number of rows."""
    with labels_path.open() as f:
        labels = {row["index"]: row["geojson"] for row in map(json.loads, f)}
    kept = sorted(labels)
    ds = load_dataset(DATASET_REPO, split=split, revision=DATASET_REVISION)
    ds = (
        ds.cast_column("image", Image(decode=False))
        .cast_column("mask", Image(decode=False))
        .select(kept)
    )

    def update(row: dict, position: int) -> dict:
        index = kept[position]
        geojson = labels[index]
        if json.loads(row["label_geojson"]) == geojson:
            return row
        with PILImage.open(io.BytesIO(row["image"]["bytes"])) as im:
            width, height = im.size
        meta = TileMeta(
            index,
            row["tile_id"],
            row["project_id"],
            row["bbox_west"],
            row["bbox_south"],
            row["bbox_east"],
            row["bbox_north"],
            width,
            height,
        )
        return {
            **row,
            "label_geojson": json.dumps(geojson),
            "num_buildings": len(geojson["features"]),
            "mask": {"bytes": _mask_tiff(geojson, meta), "path": None},
        }

    ds = ds.map(update, with_indices=True, desc=f"export {split}")
    ds = ds.cast_column("image", Image()).cast_column("mask", Image())

    data_dir = hf_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for old in data_dir.glob(f"{split}-*.parquet"):
        old.unlink()
    n_shards = max(1, math.ceil(ds.data.nbytes / SHARD_BYTES))
    for i in range(n_shards):
        shard = ds.shard(n_shards, i, contiguous=True)
        shard.to_parquet(data_dir / f"{split}-{i:05d}-of-{n_shards:05d}.parquet")
    return len(ds)


def _stats_block(card: str, hf_dir: Path) -> str:
    """Recompute the card's AUTO_STATS section from the exported shards.

    Area is the projects' AOI area (it is not derivable from the tiles), so it is carried over from the source card
    per country; that stays correct as long as every project still has tiles."""
    cols = ["project_id", "country", "num_buildings"]
    df = pd.concat(
        pd.read_parquet(f, columns=cols).assign(split=f.name.split("-")[0])
        for f in sorted((hf_dir / "data").glob("*.parquet"))
    )
    area = {
        c: float(a)
        for c, a in re.findall(
            r"^\| ([^|]+?) \| \d+ \| [\d,]+ \| [\d,]+ \| ([\d.]+) \|$",
            card,
            re.MULTILINE,
        )
    }
    country = df.groupby("country").agg(
        p=("project_id", "nunique"),
        t=("num_buildings", "size"),
        b=("num_buildings", "sum"),
    )
    split = df.groupby("split").agg(
        p=("project_id", "nunique"),
        t=("num_buildings", "size"),
        b=("num_buildings", "sum"),
        c=("country", "nunique"),
    )
    version = re.search(r"- Dataset version: (.+)", card).group(1)
    lines = [
        "## Generated Stats",
        f"- Dataset version: {version}",
        f"- Tile pairs (num_examples): {len(df):,}",
        f"- Total projects: {df.project_id.nunique()}",
        f"- Tiles with features: {(df.num_buildings > 0).sum():,}",
        f"- Tiles without features: {(df.num_buildings == 0).sum():,}",
        f"- Total polygons: {df.num_buildings.sum():,}",
        f"- Avg buildings per tile: {df.num_buildings.mean():.1f}",
        f"- Total area: ~{sum(area[c] for c in country.index):.1f} sq km",
        f"- Countries: {len(country)}",
        f"- Generated at: {datetime.now(UTC).isoformat()}",
        "",
        "### Coverage by Country",
        "",
        "| Country | Projects | Tiles | Buildings | Area (sq km) |",
        "|---------|----------|-------|-----------|-------------|",
        *(
            f"| {c} | {r.p} | {r.t:,} | {r.b:,} | {area[c]:.1f} |"
            for c, r in country.sort_values("t", ascending=False).iterrows()
        ),
        "",
        "### Data Splits",
        "",
        "| Split | Projects | Tiles | Buildings | Countries | % of Tiles |",
        "|-------|----------|-------|-----------|-----------|------------|",
        *(
            f"| {s} | {split.loc[s].p} | {split.loc[s].t:,} | {split.loc[s].b:,} | {split.loc[s].c} | {split.loc[s].t / len(df):.1%} |"
            for s in ["train", "validation", "test"]
            if s in split.index
        ),
    ]
    return re.sub(
        r"(<!-- AUTO_STATS_START -->\n).*?(\n<!-- AUTO_STATS_END -->)",
        lambda m: m[1] + "\n".join(lines) + m[2],
        card,
        flags=re.DOTALL,
    )


def write_card(hf_dir: Path, sizes: dict[str, int]) -> None:
    """Copy the source dataset card with `num_examples` and the generated stats updated to the exported data."""
    card = Path(
        hf_hub_download(
            DATASET_REPO, "README.md", repo_type="dataset", revision=DATASET_REVISION
        )
    ).read_text()
    for split, n in sizes.items():
        card = re.sub(rf"(- name: {split}\n\s+num_examples:) \d+", rf"\g<1> {n}", card)
    (hf_dir / "README.md").write_text(_stats_block(card, hf_dir))
