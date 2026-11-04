"""How the errors of the audit relate to the three losses of training (interior = building, border and vector), on a sample of tiles.

    uv run --with torch --with transformers python scripts/loss_correlation.py --issues build/audit/all.csv

The trained decoder (v0.4.1-lr-wide) is run on the tiles at 512 px, the way it was trained, and the targets of each tile are made from its labels
exactly as in training (`hot_worker.preprocess.tile_targets`). The loss of each pixel is the soft BCE of the interior and of the border, and the squared
error of the vector inside buildings (the dice term of the training loss has no per-pixel form). The model was trained on these tiles, so a high
loss is where the labels disagree with what the model has learned from all the other labels.

Two views of how the errors and the losses go together:
  tile      the strength of the issues of a kind per building in a tile against the mean loss of the tile: Spearman correlation, and the standardized weight
            of each kind in a regression of the loss on all the kinds (rank transformed, with the number of buildings), which shares the effect out
            between kinds that occur together
  region    the loss inside an issue's area, dilated by `--region` px (the general region), against the loss in the rest of the tile; and the same for the
            labels that have no issue, which is what the loss is where nothing is wrong
"""

# pyright: basic
import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely
import shapely.affinity
import torch
import torch.nn.functional as F
from PIL import Image
from shapely.geometry.base import BaseGeometry

from pipeline.layout import StoredRow, open_dataset
from pipeline.steps.common import (
    A_MIN,
    label_shapes,
    project_rows,
    raster,
    sharp_projects,
)
from predictions.models._common import fetch
from training.hot_worker import model as net
from training.hot_worker.preprocess import tile_targets

KINDS = ("shift", "ghost", "hallucination", "shedding", "merging", "geometry")  # the kinds of the issues in the CSV (`build/audit/all.csv`, written by the old audit run)
WEIGHTS = "hub:LundAISociety/dinov3-building-segmenter-by-dataset/v0.4.1-lr-wide/dinov3_decoder.pt"
SIZE = 512  # px the decoder works at
SCALE = SIZE / 256
LOSSES = ("interior", "border", "vector")


def load_model(device: torch.device):
    decoder = net.Decoder.from_state(torch.load(fetch(WEIGHTS).path, map_location=device)).to(device).eval()
    return net.load_vit(device, net.TAPS), decoder


@torch.no_grad()
def loss_maps(vit, decoder, device: torch.device, images: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """(B, 3, 512, 512) loss per pixel: interior BCE, border BCE and the vector's squared error (NaN where the target has no vector)."""
    x = torch.from_numpy(images).to(device).permute(0, 3, 1, 2).float() / 255
    xn = net.normalise(F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False))
    with torch.autocast(device.type, torch.bfloat16):
        features = net.encode(vit, xn, SIZE // 16).to(torch.bfloat16)
        logits = decoder(features, (SIZE, SIZE), xn).float()
    t = torch.from_numpy(targets).to(device).float() / 255
    interior = F.binary_cross_entropy_with_logits(logits[:, 0], t[:, 0], reduction="none")
    border = F.binary_cross_entropy_with_logits(logits[:, 1], t[:, 1], reduction="none")
    want, got = t[:, 2:4] * 2 - 1, torch.sigmoid(logits[:, 2:4]) * 2 - 1
    inside = want.square().sum(1) > 0.25  # as in Loss.vector: where the target has a vector
    vector = torch.where(inside, (got - want).square().sum(1), torch.full_like(interior, float("nan")))
    return torch.stack([interior, border, vector], 1).cpu().numpy()


def region_mean(maps: np.ndarray, mask: np.ndarray, minimum: int = 40) -> np.ndarray:
    """The mean of each loss over the pixels of `mask` (the vector only where it is defined); NaN where there are too few pixels."""
    out = np.full(3, np.nan)
    for k in range(3):
        values = maps[k][mask]
        values = values[~np.isnan(values)]
        if len(values) >= minimum:
            out[k] = values.mean()
    return out


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 10 or np.ptp(x[ok]) == 0:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x[ok])), np.argsort(np.argsort(y[ok]))
    return float(np.corrcoef(rx, ry)[0, 1])


def rank(v: np.ndarray) -> np.ndarray:
    r = np.argsort(np.argsort(v)).astype(float)
    return (r - r.mean()) / (r.std() + 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--issues", type=Path, default=Path("build/audit/all.csv"))
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--per-project", type=int, default=40, help="tiles sampled from each project")
    parser.add_argument("--min-raw", type=float, default=0.3, help="the issues with this raw score or more count")
    parser.add_argument("--region", type=float, default=8.0, help="px (of the 256 px tile) that an issue's area is widened by")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("build/audit/loss_correlation.json"))
    args = parser.parse_args()

    by_tile: dict[tuple[int, int, int], list[tuple[str, float, BaseGeometry]]] = defaultdict(list)
    for r in csv.DictReader(args.issues.open()):
        if float(r["raw"]) >= args.min_raw:
            by_tile[(int(r["project_id"]), int(r["tile_x"]), int(r["tile_y"]))].append(
                (r["kind"], float(r["raw"]), shapely.from_wkt(r["outline_wkt"]))
            )
    ds = open_dataset(args.dataset)
    rng = np.random.default_rng(args.seed)
    rows: list[int] = []
    for project in sorted(p for p in sharp_projects() if p in ds.projects):
        project_tiles = project_rows(ds, project)
        rows += sorted(int(i) for i in rng.choice(project_tiles, size=min(len(project_tiles), args.per_project), replace=False))
    print(f"{len(rows)} tiles from {len(set(rows))} rows", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    vit, decoder = load_model(device)
    tiles = []  # per tile: mean losses, buildings, strength per kind
    regions = []  # per issue or control region: kind (or "none"), losses in it, losses in the rest of the tile
    batch: list[StoredRow] = []

    def run_batch() -> None:
        images = np.stack([np.asarray(Image.open(io.BytesIO(b["image"])).convert("RGB")) for b in batch])
        targets = np.stack([tile_targets(b["labels"], (b["tile_x"], b["tile_y"]), SIZE, 2.0, 1.0) for b in batch])  # pyright: ignore[reportArgumentType]  # the worker's Label is a TypedDict of its own
        maps = loss_maps(vit, decoder, device, images, targets)
        for b, m in zip(batch, maps, strict=True):
            key = (b["project_id"], b["tile_x"], b["tile_y"])
            labels = [s for s in label_shapes(b["labels"], key) if s.area >= A_MIN]
            issues = by_tile.get(key, [])
            strength = {k: sum(raw for kind, raw, _ in issues if kind == k) for k in KINDS}
            grown = [(kind, shapely.affinity.scale(g.buffer(args.region), SCALE, SCALE, origin=(0, 0))) for kind, _, g in issues]
            masks = [(kind, raster(g, 0, 0, SIZE, SIZE) > 0) for kind, g in grown]
            flagged = np.zeros((SIZE, SIZE), bool)
            for _, mask in masks:
                flagged |= mask
            rest = region_mean(m, ~flagged if (~flagged).sum() > 2000 else np.ones((SIZE, SIZE), bool), 2000)
            tiles.append(
                {
                    "key": key,
                    "buildings": len(labels),
                    "strength": strength,
                    "loss": region_mean(m, np.ones((SIZE, SIZE), bool), 100),
                    "rest": rest,
                }
            )
            for kind, mask in masks:
                regions.append({"kind": kind, "in": region_mean(m, mask), "rest": rest})
            for s in labels:  # labels with no issue near them: what the loss is where nothing is flagged
                mask = raster(shapely.affinity.scale(s.geometry.buffer(args.region), SCALE, SCALE, origin=(0, 0)), 0, 0, SIZE, SIZE) > 0
                if not mask[flagged].any():
                    regions.append({"kind": "none", "in": region_mean(m, mask), "rest": rest})
        batch.clear()

    for n, row in enumerate(ds.rows(rows), 1):
        batch.append(row)
        if len(batch) == args.batch:
            run_batch()
            print(f"\r{n}/{len(rows)} tiles", end="", flush=True)
    if batch:
        run_batch()
    print()

    # ---- tile level
    ok = [t for t in tiles if t["buildings"] > 0 and not np.isnan(t["loss"]).all()]
    loss = np.array([t["loss"] for t in ok])
    nb = np.array([t["buildings"] for t in ok], float)
    per_building = {k: np.array([t["strength"][k] / t["buildings"] for t in ok]) for k in KINDS}
    result: dict = {"tiles": len(ok), "issues_regions": len(regions)}
    print(
        f"\n{len(ok)} tiles. Spearman correlation between the strength of the issues of a kind per building in a tile, and the mean loss of the tile"
    )
    print(f"{'':14}" + "".join(f"{loss_name:>10}" for loss_name in LOSSES))
    sp = {}
    for k in KINDS:
        sp[k] = [spearman(per_building[k], loss[:, j]) for j in range(3)]
        print(f"{k:14}" + "".join(f"{v:10.2f}" for v in sp[k]))
    total = np.sum([per_building[k] for k in KINDS], axis=0)
    print(f"{'all kinds':14}" + "".join(f"{spearman(total, loss[:, j]):10.2f}" for j in range(3)))
    print(
        f"{'buildings':14}"
        + "".join(f"{spearman(nb, loss[:, j]):10.2f}" for j in range(3))
        + "   (for reference: the number of buildings in the tile)"
    )
    X = np.column_stack([rank(per_building[k]) for k in KINDS] + [rank(np.log(nb))])
    betas, r2 = {}, []
    print("\nstandardized weight of each kind in a rank regression of the tile loss on all the kinds and the number of buildings (and R²)")
    print(f"{'':14}" + "".join(f"{loss_name:>10}" for loss_name in LOSSES))
    cols = []
    for j in range(3):
        y = loss[:, j]
        good = ~np.isnan(y)
        w, *_ = np.linalg.lstsq(X[good], rank(y[good]), rcond=None)
        pred = X[good] @ w
        r2.append(1 - np.sum((rank(y[good]) - pred) ** 2) / np.sum(rank(y[good]) ** 2))
        cols.append(w)
    for i, k in enumerate([*KINDS, "buildings"]):
        betas[k] = [float(c[i]) for c in cols]
        print(f"{k:14}" + "".join(f"{c[i]:10.2f}" for c in cols))
    print(f"{'R²':14}" + "".join(f"{v:10.2f}" for v in r2))
    result["spearman"], result["beta"], result["r2"] = sp, betas, [float(v) for v in r2]

    # ---- region level
    print(
        f"\nthe loss inside the area of an issue (widened by {args.region:g} px) relative to the rest of the tile: median ratio (share of regions above 1) [regions]"
    )
    print(f"{'':14}" + "".join(f"{loss_name:>22}" for loss_name in LOSSES))
    lift = {}
    for kind in [*KINDS, "none"]:
        mine = [r for r in regions if r["kind"] == kind]
        cells, entry = [], []
        for j in range(3):
            ratios = np.array(
                [r["in"][j] / r["rest"][j] for r in mine if not np.isnan(r["in"][j]) and not np.isnan(r["rest"][j]) and r["rest"][j] > 0]
            )
            if len(ratios) >= 5:
                cells.append(f"{np.median(ratios):6.2f} ({np.mean(ratios > 1):4.0%}) [{len(ratios):>4}]")
                entry.append({"median": float(np.median(ratios)), "above_1": float(np.mean(ratios > 1)), "n": len(ratios)})
            else:
                cells.append("                -   ")
                entry.append(None)
        lift["no issue (labels)" if kind == "none" else kind] = entry
        print(f"{'no issue' if kind == 'none' else kind:14}" + "".join(f"{c:>22}" for c in cells))
    result["region"] = lift
    base = lift["no issue (labels)"]
    print(
        "\nthe same relative to the labels with no issue (the median ratio of the kind over that of the no-issue regions, and the share of its regions above the median of the no-issue ones)"
    )
    print(f"{'':14}" + "".join(f"{loss_name:>16}" for loss_name in LOSSES))
    result["lift_over_no_issue"] = {}
    for kind in KINDS:
        cells, entry = [], []
        for j in range(3):
            mine = [
                r["in"][j] / r["rest"][j]
                for r in regions
                if r["kind"] == kind and not np.isnan(r["in"][j]) and not np.isnan(r["rest"][j]) and r["rest"][j] > 0
            ]
            if base[j] and len(mine) >= 5:
                lifted = float(np.median(mine) / base[j]["median"])
                above = float(np.mean(np.array(mine) > base[j]["median"]))
                cells.append(f"{lifted:6.2f}x ({above:4.0%})")
                entry.append({"lift": lifted, "above_control_median": above})
            else:
                cells.append("       -       ")
                entry.append(None)
        result["lift_over_no_issue"][kind] = entry
        print(f"{kind:14}" + "".join(f"{c:>16}" for c in cells))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    with args.out.with_suffix(".tiles.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["project_id", "tile_x", "tile_y", "buildings", *LOSSES, *(f"{k}_strength" for k in KINDS)])
        for t in ok:
            w.writerow([*t["key"], t["buildings"], *(f"{v:.4f}" for v in t["loss"]), *(f"{t['strength'][k]:.3f}" for k in KINDS)])
    print(f"\nin {args.out} and {args.out.with_suffix('.tiles.csv')}")


if __name__ == "__main__":
    main()
