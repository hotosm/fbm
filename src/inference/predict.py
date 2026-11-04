"""An image -> its buildings as GeoJSON: the by-dataset model as ONNX (scripts/export_web_onnx.py), then the postprocessing (`hotpost`: rust/).

The model was trained on 256 px tiles at zoom 19 (about 0.3 m per pixel at the equator), so a georeferenced image (a GeoTIFF) is resampled
to that first, and a plain image (png/jpg) is too if `--gsd` says how many metres its pixels are. It runs in 256 px chips that overlap,
blended with a Gaussian. The model gives maps at twice the chip's resolution, so the buildings are found on a grid twice as fine as the
resampled image. A GeoTIFF's buildings are in lon/lat; a plain image's are in its pixels (x right, y down), with no CRS.

    uv run predict-hot image.tif                      # -> image.geojson
    uv run predict-hot photo.jpg --gsd 0.1            # metres per pixel; without it, a png/jpg is used as it is
"""

import argparse
import json
import math
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import hotpost
import numpy as np
import onnxruntime as ort
import rasterio
import shapely
import shapely.affinity
import shapely.wkb
from numpy.typing import NDArray
from PIL import Image
from rasterio.crs import CRS
from rasterio.errors import NotGeoreferencedWarning
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_geom
from shapely.geometry.base import BaseGeometry

from inference import postprocess_vector
from pipeline.tile import SIZE, Z

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "map-inspector" / "public" / "models" / "model_fp32.onnx"  # v0.4.1-lr-wide, where export_web_onnx.py writes it
CHIP = SIZE
Z19_M = 2 * math.pi * 6378137 / (CHIP * 2**Z)  # metres per pixel of a zoom 19 tile at the equator; times cos(latitude) elsewhere


def read(path: Path) -> tuple[NDArray[np.uint8], rasterio.Affine | None, CRS | None]:
    """RGB uint8 [H, W, 3], and the affine and CRS if the file has them."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        src = rasterio.open(path)
    with src:
        if src.crs is None:
            return np.asarray(Image.open(path).convert("RGB")), None, None
        if src.count < 3 or src.dtypes[0] != "uint8":
            raise SystemExit(f"{path}: needs 3 uint8 bands (RGB), not {src.count} {src.dtypes[0]}")
        return np.moveaxis(src.read([1, 2, 3]), 0, -1), src.transform, src.crs


def ground_gsd(transform: rasterio.Affine, crs: CRS, w: int, h: int) -> tuple[float, float]:
    """Metres per pixel on the ground at the image's centre, and its latitude."""
    (lon0, lon1), (lat0, lat1) = warp_points(crs, "EPSG:4326", *zip(transform * (w / 2, h / 2), transform * (w / 2 + 1, h / 2), strict=True))
    return 6378137 * math.hypot(math.radians(lon1 - lon0) * math.cos(math.radians(lat0)), math.radians(lat1 - lat0)), lat0


def predict_maps(session: ort.InferenceSession, rgb: NDArray[np.uint8], stride: int = 192) -> NDArray[np.uint8]:
    """uint8 maps [4, 2H, 2W] (interior, perimeter, vector x, vector y; value / 255) of an RGB image of any size."""
    h, w, _ = rgb.shape
    ph, pw = max(h, CHIP), max(w, CHIP)
    img = np.zeros((ph, pw, 3), np.uint8)
    img[:h, :w] = rgb

    def starts(n: int) -> list[int]:
        s = list(range(0, n - CHIP + 1, stride))
        return s if s[-1] + CHIP == n else [*s, n - CHIP]

    g = np.exp(-0.5 * ((np.arange(2 * CHIP) - (2 * CHIP - 1) / 2) / (0.125 * 2 * CHIP)) ** 2)
    kernel = np.outer(g, g).astype(np.float32)
    acc, weight = np.zeros((4, 2 * ph, 2 * pw), np.float32), np.zeros((2 * ph, 2 * pw), np.float32)
    for r in starts(ph):
        for c in starts(pw):
            maps = session.run(None, {"image": img[None, r : r + CHIP, c : c + CHIP]})[0][0]  # uint8 [4, 512, 512]  # pyright: ignore[reportIndexIssue, reportUnknownMemberType, reportUnknownVariableType]  # onnxruntime types the output as possibly sparse
            acc[:, 2 * r : 2 * (r + CHIP), 2 * c : 2 * (c + CHIP)] += maps * kernel
            weight[2 * r : 2 * (r + CHIP), 2 * c : 2 * (c + CHIP)] += kernel
    return np.rint(acc / weight)[:, : 2 * h, : 2 * w].astype(np.uint8)


def buildings(maps: NDArray[np.uint8]) -> list[tuple[BaseGeometry, float]]:
    """(regular outline in the maps' pixels, mean interior probability) of each building, found and outlined by `hotpost`."""
    _, h, w = maps.shape
    square = np.zeros((4, max(h, w), max(h, w)), np.uint8)  # hotpost takes square maps
    square[:, :h, :w] = maps
    labels = hotpost.instance_map(square, asdict(postprocess_vector.DEFAULT))
    score = np.bincount(labels.ravel(), square[0].ravel() / 255) / np.maximum(np.bincount(labels.ravel()), 1)  # pyright: ignore[reportUnknownVariableType]  # numpy's bincount stub with weights
    # the regular settings are px of a 512 px tile's maps, and hotpost scales them to the grid as if it were one tile: undone, since every
    # pixel of these maps is the size of a pixel of a tile's maps however large the image is
    f, regular = 512 / len(labels), hotpost.regular_defaults()
    regular |= {k: regular[k] * f for k in ("sigma", "tolerance", "chamfer", "max_move")} | {"min_area": regular["min_area"] * f * f}
    return [(g, float(score[k])) for k, wkb in hotpost.outlines(labels, regular) if not (g := shapely.wkb.loads(wkb)).is_empty]  # pyright: ignore[reportUnknownArgumentType]  # score, see above


def main() -> None:
    parser = argparse.ArgumentParser(description="The buildings in an RGB image (png/jpg, or a GeoTIFF) as GeoJSON")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="GeoJSON (default: <image>.geojson)")
    parser.add_argument("--gsd", type=float, default=None, help="metres per pixel of a png/jpg, to resample it to what the model was trained on")
    args = parser.parse_args()
    if not MODEL.exists():
        raise SystemExit(f"no model at {MODEL}: export one with\n  uv run --with torch --with transformers --with onnx --with onnxscript "
                         f"--with onnxconverter-common python scripts/export_web_onnx.py v0.4.1-lr-wide {MODEL.parent}")

    rgb, transform, crs = read(args.image)
    h, w, _ = rgb.shape
    if transform is not None and crs is None:
        raise SystemExit(f"{args.image}: has a transform but no CRS")
    if transform is not None and crs is not None:
        gsd, lat = ground_gsd(transform, crs, w, h)
        target = Z19_M * math.cos(math.radians(lat))
    else:
        gsd, target = args.gsd, Z19_M
    scale = 1.0 if gsd is None else gsd / target
    if abs(scale - 1) < 0.02:  # close enough to the model's resolution already
        scale = 1.0
    if scale != 1.0:
        rgb = np.asarray(Image.fromarray(rgb).resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS))
    print(f"{args.image.name}: {w}x{h} px" + (f", {gsd:.3f} m/px, resampled x{scale:.2f} to {rgb.shape[1]}x{rgb.shape[0]}" if scale != 1.0 else ""))

    t = time.perf_counter()
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    maps = predict_maps(session, rgb)
    t_model = time.perf_counter() - t
    found = buildings(maps)
    print(f"{len(found)} buildings, model {t_model:.1f} s, postprocessing {time.perf_counter() - t - t_model:.1f} s")

    # the maps' pixel corners -> the image's pixels, and on to lon/lat through its affine
    a = transform
    features: list[dict[str, object]] = []
    for g, score in found:
        g = shapely.transform(g, lambda xy: xy / (2 * scale))
        if a is not None and crs is not None:  # both, see above
            g = shapely.affinity.affine_transform(g, [a.a, a.b, a.d, a.e, a.c, a.f])
            g = shapely.geometry.shape(transform_geom(crs, "EPSG:4326", shapely.geometry.mapping(g)))
        features.append({"type": "Feature", "properties": {"score": round(score, 3)}, "geometry": shapely.geometry.mapping(g)})
    out = args.out or args.image.with_suffix(".geojson")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    print(f"-> {out}" + ("" if a is not None else " (pixel coordinates)"))


if __name__ == "__main__":
    main()
