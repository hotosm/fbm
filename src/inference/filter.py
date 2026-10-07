"""Score every tile in a split by agreement between model prediction and label."""

import argparse
import csv
from pathlib import Path

import numpy as np
from datasets import load_dataset

from inference.model import DATASET_REPO, DATASET_REVISION, SIZE, THRESHOLD, load_session, predict


def _center_crop(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[:2]
    top, left = (h - SIZE) // 2, (w - SIZE) // 2
    return a[top : top + SIZE, left : left + SIZE]


def tile_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    union = (pred | gt).sum()
    return 1.0 if union == 0 else float((pred & gt).sum() / union)


def score_split(split: str, out_csv: Path, batch: int = 64, limit: int | None = None) -> None:
    ds = load_dataset(DATASET_REPO, split=split, revision=DATASET_REVISION)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    session = load_session()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "iou", "gt_frac", "pred_frac"])
        for start in range(0, len(ds), batch):
            rows = ds[start : start + batch]
            images = [np.asarray(im.convert("RGB")) for im in rows["image"]]
            probs = predict(session, images)
            for offset, (prob, mask) in enumerate(zip(probs, rows["mask"], strict=True)):
                gt = np.asarray(mask)
                gt = _center_crop(gt[..., 0] if gt.ndim == 3 else gt) > 0
                pred = prob > THRESHOLD
                writer.writerow([start + offset, tile_iou(pred, gt), gt.mean(), pred.mean()])
            print(f"{min(start + batch, len(ds))}/{len(ds)}", end="\r", flush=True)
    print(f"\nwrote {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="train")
    parser.add_argument("--out", type=Path, default=Path("outputs/scores_train.csv"))
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    score_split(args.split, args.out, batch=args.batch, limit=args.limit)


if __name__ == "__main__":
    main()
