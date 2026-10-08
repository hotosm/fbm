"""Turn pipeline outputs into a copy of the HF dataset with the cleaned labels, ready to upload.

For each split, the rows of the pinned dataset are filtered to the tiles kept by the pipeline (`labels.jsonl`), and
for tiles whose labels changed `label_geojson`, `num_buildings` and `mask` are rewritten (the mask is the labels
rasterised on the tile grid as 0/255, like the original). Every other column is copied unchanged, so the schema
matches the source dataset.

Written to `hf_dir`:
  data/<split>-XXXXX-of-YYYYY.parquet   same naming as the source repo
  README.md                             the source dataset card, with the split sizes updated

Upload with: hf upload <repo> <hf_dir> --repo-type dataset
"""

import io
import json
import math
import re
from pathlib import Path

import numpy as np
import shapely
from datasets import Image, load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image as PILImage
from rasterio.features import rasterize

from inference.model import DATASET_REPO, DATASET_REVISION
from pipeline.base import GeoJSON, TileMeta

SHARD_BYTES = 500_000_000  # target parquet shard size


def _mask_tiff(geojson: GeoJSON, meta: TileMeta) -> bytes:
    geoms = [shapely.geometry.shape(f["geometry"]) for f in geojson["features"] if f.get("geometry")]
    geoms = [g for g in geoms if not g.is_empty]
    mask = np.zeros((meta.height, meta.width), dtype=np.uint8)
    if geoms:
        mask = rasterize(geoms, out_shape=mask.shape, transform=meta.transform).astype(np.uint8) * 255
    buf = io.BytesIO()
    PILImage.fromarray(mask, mode="L").save(buf, format="TIFF")
    return buf.getvalue()


def export_split(split: str, labels_path: Path, hf_dir: Path) -> int:
    """Write the kept tiles of `split` with their final labels as parquet shards; return the number of rows."""
    with labels_path.open() as f:
        labels = {row["index"]: row["geojson"] for row in map(json.loads, f)}
    kept = sorted(labels)
    ds = load_dataset(DATASET_REPO, split=split, revision=DATASET_REVISION)
    ds = ds.cast_column("image", Image(decode=False)).cast_column("mask", Image(decode=False)).select(kept)

    def update(row: dict, position: int) -> dict:
        index = kept[position]
        geojson = labels[index]
        if json.loads(row["label_geojson"]) == geojson:
            return row
        with PILImage.open(io.BytesIO(row["image"]["bytes"])) as im:
            width, height = im.size
        meta = TileMeta(
            index, row["tile_id"], row["bbox_west"], row["bbox_south"], row["bbox_east"], row["bbox_north"], width, height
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


def write_card(hf_dir: Path, sizes: dict[str, int]) -> None:
    """Copy the source dataset card with `num_examples` set to the exported split sizes."""
    card = Path(hf_hub_download(DATASET_REPO, "README.md", repo_type="dataset", revision=DATASET_REVISION)).read_text()
    for split, n in sizes.items():
        card = re.sub(rf"(- name: {split}\n\s+num_examples:) \d+", rf"\g<1> {n}", card)
    (hf_dir / "README.md").write_text(card)
