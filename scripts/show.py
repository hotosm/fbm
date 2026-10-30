"""Draw the issues of a CSV written by `run.py` on the tiles: the labels in red, the first model's buildings in cyan, the issue in yellow.

    uv run python scripts/show.py --issues build/audit/sample.csv --kind shift --n 6 --out build/audit/shift.png

The issues with the highest confidence come first; `--skip` starts further down (to see what a lower confidence looks like), and
`--project` keeps one project. Each panel says the kind, the project, the tile and the confidence.
"""

# pyright: basic
import argparse
import csv
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw

from pipeline.layout import open_dataset
from pipeline.steps.audit.common import MODELS, Predictions, label_shapes

SCALE = 2


def outline(draw: ImageDraw.ImageDraw, geometry: shapely.geometry.base.BaseGeometry, colour: tuple[int, int, int], width: int = 2) -> None:
    for part in getattr(geometry, "geoms", [geometry]):
        if part.geom_type == "Polygon" and not part.is_empty:
            for ring in [part.exterior, *part.interiors]:
                draw.line([(x * SCALE, y * SCALE) for x, y in ring.coords], fill=colour, width=width)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="build/v1.1")
    parser.add_argument("--issues", type=Path, required=True)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--project", type=int)
    parser.add_argument("--n", type=int, default=6)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        r
        for r in csv.DictReader(args.issues.open())
        if r["kind"] == args.kind and (args.project is None or int(r["project_id"]) == args.project)
    ]
    rows = sorted(rows, key=lambda r: -float(r["confidence"]))[args.skip : args.skip + args.n]
    ds = open_dataset(args.dataset)
    index = {key: i for i, key in enumerate(zip(*(ds.keys.column(c).to_pylist() for c in ("project_id", "tile_x", "tile_y")), strict=True))}
    model = Predictions(MODELS[0])
    size = 256 * SCALE
    sheet = Image.new("RGB", (args.columns * size, ((len(rows) + args.columns - 1) // args.columns) * (size + 18)), "white")
    for n, r in enumerate(rows):
        key = (int(r["project_id"]), int(r["tile_x"]), int(r["tile_y"]))
        row = next(ds.rows([index[key]]))
        image = Image.fromarray(np.asarray(Image.open(__import__("io").BytesIO(row["image"])).convert("RGB"))).resize(
            (size, size), Image.Resampling.LANCZOS
        )
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        issue = shapely.from_wkt(r["outline_wkt"])
        for part in getattr(issue, "geoms", [issue]):
            if part.geom_type == "Polygon":
                draw.polygon([(x * SCALE, y * SCALE) for x, y in part.exterior.coords], fill=(255, 230, 0, 70))
        image = Image.alpha_composite(image.convert("RGBA"), layer).convert("RGB")
        draw = ImageDraw.Draw(image)
        for shape in model.shapes(key):
            outline(draw, shape.geometry, (0, 220, 255), 1)
        for shape in label_shapes(row["labels"], key):
            outline(draw, shape.geometry, (255, 40, 40), 2)
        outline(draw, issue, (255, 230, 0), 2)
        x, y = (n % args.columns) * size, (n // args.columns) * (size + 18)
        sheet.paste(image, (x, y + 18))
        ImageDraw.Draw(sheet).text(
            (x + 3, y + 3), f"{args.kind} {key[0]} {key[1]},{key[2]}  confidence {float(r['confidence']):.2f}", fill="black"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"{len(rows)} issues in {args.out}")


if __name__ == "__main__":
    main()
