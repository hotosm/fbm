"""Score every tile in a split by agreement between model prediction and label."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np

from inference.model import SIZE, load_session, predict_maps
from inference.postprocess import building_mask
from pipeline.dataset import iter_tiles, label_mask, split_size


def _center_crop(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    top, left = (h - SIZE) // 2, (w - SIZE) // 2
    return a[top : top + SIZE, left : left + SIZE]


def tile_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = (pred | gt).sum()
    return 1.0 if union == 0 else float((pred & gt).sum() / union)


def score_split(split: str, out_csv: Path, batch: int = 64, limit: int | None = None, source: str | None = None) -> None:
    session = load_session()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    total = min(limit, split_size(split, source)) if limit is not None else split_size(split, source)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project_id", "tile_x", "tile_y", "iou", "gt_frac", "pred_frac"])
        done = 0
        for chunk in itertools.batched(iter_tiles(split, limit=limit, source=source), batch):
            interior, boundary, contact = predict_maps(session, [tile.image for tile in chunk])
            for k, tile in enumerate(chunk):
                gt = _center_crop(label_mask(tile.buildings, tile.meta))
                pred = building_mask(interior[k], boundary[k], contact[k])
                writer.writerow([*tile.meta.key, tile_iou(pred, gt), gt.mean(), pred.mean()])
            done += len(chunk)
            print(f"{done}/{total}", end="\r", flush=True)
    print(f"\nwrote {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--dataset", default=None, help="Dataset version: a folder or hub:<repo>@<revision> (default: pinned)")
    parser.add_argument("--out", type=Path, default=Path("outputs/scores_train.csv"))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    score_split(args.split, args.out, batch=args.batch, limit=args.limit, source=args.dataset)


if __name__ == "__main__":
    main()
