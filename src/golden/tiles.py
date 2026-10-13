"""What the golden-set editor gets for a tile and does with what it sends back.

The editor works in the pixel coordinates of the tile (x right, y down, 0..width), so it does no geography: labels and
predicted buildings are sent as polygons in pixels, edited labels come back in pixels, and are stored as GeoJSON in lon/lat.

A building that crosses the tile border is stored as one piece per tile. To be moved or rotated as a whole, the piece on
the tile is joined with the pieces of the same building on the 8 neighbouring tiles of the project; what the editor sends
back is cut to the tile again when it is saved.

The model's view comes from a prediction set (default unet-efficientnet): its buildings as polygons, and its building
probability per pixel (`channels.parquet`, downloaded once, 0.8 GB). A label's signal is the mean probability over its
pixels on the tile, which the editor uses to colour it.

The dataset's images are the project's OpenAerialMap imagery at z19 (about 0.3 m/px). Most projects were flown by drone
at 3-10 cm/px, so the editor can show the same imagery sharper: titiler tiles of the project's COG, as hot-map's OAM
layer does, at the zoom where they stop gaining detail.
"""

import io
import json
import logging
import math
import re
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import rasterio
import shapely
from huggingface_hub import hf_hub_download
from PIL import Image
from shapely.affinity import affine_transform, translate
from shapely.geometry import Polygon, mapping, shape
from shapely.geometry.base import BaseGeometry

from pipeline.base import Building, Key, TileMeta
from pipeline.dataset import rasterise
from pipeline.layout import Dataset, _polygonal, clip_to_tile
from pipeline.predictions import REPO, PredictionSet
from pipeline.steps.align_shift import MAX_SHIFT_M, MIN_SHIFT_GAIN, _iou_surface
from pipeline.tile import tile_x, tile_y
from predictions.format import LEVELS, unpack

log = logging.getLogger(__name__)

SIZE = 256
# the project's COG, which tiles.openaerialmap.org redirects to; titiler sends CORS headers, so the browser can load its tiles
OAM = re.compile(r"^https://tiles\.openaerialmap\.org/(.+)/\{z\}/\{x\}/\{y\}$")
COG = "https://oin-hotosm-temp.s3.us-east-1.amazonaws.com/{}.tif"
TITILER = "https://titiler.hotosm.org/cog"
MAX_DRONE_ZOOM = 22  # 3.7 cm/px at the equator
NEIGHBOURS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dx, dy) != (0, 0)]
FIT_MIN_GAIN = 0.05  # a single label is only moved onto a predicted building when that fits it this much better
# a predicted building is shown regularised: its minimum rotated rectangle when that covers it this well (IoU), else its
# outline simplified by REGULAR_TOL_PX and with the edges within REGULAR_ANGLE of its main directions made square to them
REGULAR_RECT_IOU = 0.85
REGULAR_TOL_PX = 1.5
REGULAR_ANGLE = math.radians(20)
REGULAR_MIN_IOU = 0.8  # a regularised outline that strays further from the model's is not used


def key_str(key: Key) -> str:
    return "/".join(map(str, key))


def parse_key(key: str) -> Key:
    project_id, x, y = (int(v) for v in key.split("/"))
    return project_id, x, y


def meta(key: Key) -> TileMeta:
    return TileMeta(*key, SIZE, SIZE)


def _to_px(t: rasterio.Affine) -> list[float]:
    """The shapely affine that maps lon/lat to the pixels of the tile with pixel -> lon/lat transform `t`."""
    i = ~t
    return [i.a, i.b, i.d, i.e, i.c, i.f]


def _to_lonlat(t: rasterio.Affine) -> list[float]:
    return [t.a, t.b, t.d, t.e, t.c, t.f]


def _rings(g: BaseGeometry) -> list[list[list[list[float]]]]:
    """Each polygon of `g` as its rings (exterior first) of [x, y] points, without the closing point."""
    return [
        [[[round(x, 3), round(y, 3)] for x, y, *_ in ring.coords[:-1]] for ring in (p.exterior, *p.interiors)]
        for p in shapely.get_parts(g)
        if p.geom_type == "Polygon" and not p.is_empty
    ]


def _polygon(rings: list[list[list[float]]]) -> Polygon | None:
    rings = [r for r in rings if len(r) >= 3]
    if not rings:
        return None
    return Polygon(rings[0], rings[1:])


def metres_per_px(m: TileMeta) -> tuple[float, float]:
    t = m.transform
    lat = (m.south + m.north) / 2
    return t.a * 111_320 * math.cos(math.radians(lat)), -t.e * 110_540


def native_resolution(cog: str) -> float:
    """The metres per pixel of a COG, as titiler reads it; raises OSError when titiler can't be reached."""
    with urllib.request.urlopen(f"{TITILER}/info?url={cog}", timeout=30) as res:
        info = json.load(res)
    west, south, east, north = info["bounds"]
    native = (east - west) / info["width"]
    if "4326" in str(info.get("crs")):  # degrees
        native *= 111_320 * math.cos(math.radians((south + north) / 2))
    return native


def drone_zoom(native: float, metres_per_px_z19: float) -> int:
    """The zoom (19..22) whose tiles match imagery of `native` m/px: 19 when it is no sharper than the dataset's tiles."""
    return 19 + max(0, min(MAX_DRONE_ZOOM - 19, round(math.log2(metres_per_px_z19 / native))))


def drone_imagery(imagery_url: str, metres_per_px_z19: float) -> dict[str, Any] | None:
    """The project's imagery as titiler tiles: their URL template and the zoom (19..22) matching its native resolution."""
    m = OAM.match(imagery_url)
    if m is None:
        return None
    cog = COG.format(m.group(1))
    try:
        native = native_resolution(cog)
    except OSError as e:
        log.warning("no drone imagery info for %s: %s", cog, e)
        return None
    zoom = drone_zoom(native, metres_per_px_z19)
    return {"url": f"{TITILER}/tiles/WebMercatorQuad/{{z}}/{{x}}/{{y}}@1x?url={cog}", "zoom": zoom, "metres_per_px": native}


def drone_projects(ds: Dataset) -> dict[int, float | None]:
    """Each project's native m/px when its imagery is sharper than the dataset's z19 tiles (drone), else None.

    Raises OSError when titiler can't be asked about a project, so a project is never left out by a network error."""

    def one(item: tuple[int, dict[str, Any]]) -> tuple[int, float | None]:
        project, info = item
        m = OAM.match(info["imagery_url"])
        if m is None:
            return project, None
        native = native_resolution(COG.format(m.group(1)))
        west, south, east, north = info["bbox"]
        z19 = metres_per_px(TileMeta(project, tile_x((west + east) / 2), tile_y((south + north) / 2), SIZE, SIZE))[0]
        return project, native if drone_zoom(native, z19) > 19 else None

    with ThreadPoolExecutor(16) as pool:
        return dict(pool.map(one, ds.projects.items()))


def _iou(a: BaseGeometry, b: BaseGeometry) -> float:
    union = a.union(b).area
    return a.intersection(b).area / union if union else 0.0


def _square_ring(ring: np.ndarray, angle: float) -> np.ndarray | None:
    """The closed `ring` (first point repeated) with its edges near `angle` or square to it made exactly so: each run of
    such edges becomes one line through their length-weighted middle, other edges stay as they are, and the corners are
    where consecutive lines meet. None when it can't be done (too few edges, near-parallel neighbours)."""
    c, s = math.cos(angle), math.sin(angle)
    p = ring[:-1] @ np.array([[c, -s], [s, c]])  # rotated so the main direction is x
    n = len(p)
    if n < 3:
        return None
    d = np.roll(p, -1, axis=0) - p
    length = np.hypot(d[:, 0], d[:, 1])
    theta = np.arctan2(d[:, 1], d[:, 0]) % math.pi
    kind = np.where(np.minimum(theta, math.pi - theta) < REGULAR_ANGLE, 0, np.where(abs(theta - math.pi / 2) < REGULAR_ANGLE, 1, 2))
    # runs of consecutive edges of the same axis (0 = x, 1 = y), starting where a run begins
    start = next((i for i in range(n) if kind[i] == 2 or kind[i] != kind[i - 1]), None)
    if start is None:
        return None
    lines: list[tuple[int, np.ndarray, np.ndarray]] = []  # (kind, a point on the line, its direction)
    i = 0
    while i < n:
        j = (start + i) % n
        if kind[j] == 2:
            lines.append((2, p[j], d[j]))
            i += 1
            continue
        run = [j]
        while i + len(run) < n and kind[(start + i + len(run)) % n] == kind[j]:
            run.append((start + i + len(run)) % n)
        w = length[run]
        mid = (p[run] + d[run] / 2).T @ w / w.sum()
        lines.append((int(kind[j]), mid, np.array([1.0, 0.0]) if kind[j] == 0 else np.array([0.0, 1.0])))
        i += len(run)
    if len(lines) < 3:
        return None
    corners = []
    for (_, a, u), (_, b, v) in zip(lines, lines[1:] + lines[:1], strict=True):
        cross = u[0] * v[1] - u[1] * v[0]
        if abs(cross) < math.sin(REGULAR_ANGLE) * np.hypot(*u) * np.hypot(*v):
            return None
        t = ((b[0] - a[0]) * v[1] - (b[1] - a[1]) * v[0]) / cross
        corners.append(a + t * u)
    out = np.array(corners) @ np.array([[c, s], [-s, c]])
    return np.vstack([out, out[:1]])


def regularise(g: BaseGeometry) -> BaseGeometry:
    """A predicted building with fewer, squarer corners than the model's pixel outline (see REGULAR_*)."""
    out = []
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon" or p.is_empty:
            continue
        rect = shapely.minimum_rotated_rectangle(p)
        if rect.geom_type != "Polygon":  # a sliver
            out.append(p)
            continue
        if _iou(p, rect) >= REGULAR_RECT_IOU:
            out.append(rect)
            continue
        simple = p.simplify(REGULAR_TOL_PX, preserve_topology=True)
        x, y = np.asarray(rect.exterior.coords)[:2].T
        angle = math.atan2(y[1] - y[0], x[1] - x[0])
        rings = [_square_ring(np.asarray(r.coords), angle) for r in (simple.exterior, *simple.interiors)]
        square = None if rings[0] is None else Polygon(rings[0], [r for r in rings[1:] if r is not None]).simplify(0)
        out.append(square if square is not None and square.is_valid and _iou(p, square) >= REGULAR_MIN_IOU else simple)
    return shapely.union_all(out) if len(out) > 1 else (out[0] if out else g)


class TileSource:
    """The tiles of a dataset version with the labels, predictions and probabilities the editor shows."""

    def __init__(self, ds: Dataset, prediction_set: str):
        self.ds = ds
        self.predictions = PredictionSet(prediction_set)
        keys = ds.keys.to_pydict()
        self._drone: dict[int, dict[str, Any] | None] = {}
        self.row_of: dict[Key, int] = {k: i for i, k in enumerate(zip(keys["project_id"], keys["tile_x"], keys["tile_y"], strict=True))}

    # ------------------------------------------------------------ reading

    @lru_cache(maxsize=24)  # noqa: B019  # one source per process
    def _group(self, file: int, group: int, columns: tuple[str, ...]) -> dict[str, list]:
        return pq.ParquetFile(self.ds.file(self.ds.files[file]["path"])).read_row_group(group, columns=list(columns)).to_pydict()

    def _row(self, key: Key, columns: tuple[str, ...]) -> dict[str, Any] | None:
        row = self.row_of.get(key)
        if row is None:
            return None
        file = int(np.searchsorted(self.ds._starts, row, side="right")) - 1
        local, md = row - int(self.ds._starts[file]), pq.ParquetFile(self.ds.file(self.ds.files[file]["path"])).metadata
        group = 0
        while local >= md.row_group(group).num_rows:
            local, group = local - md.row_group(group).num_rows, group + 1
        values = self._group(file, group, columns)
        return {c: values[c][local] for c in columns}

    def image(self, key: Key) -> bytes | None:
        row = self._row(key, ("image",))
        return None if row is None else row["image"]["bytes"]

    def labels(self, key: Key) -> list[Building]:
        row = self._row(key, ("labels",))
        return [] if row is None else [Building(p["osm_id"], shapely.from_wkb(p["geometry"])) for p in row["labels"]]

    @cached_property
    def _channels(self) -> pq.ParquetFile:
        path = hf_hub_download(REPO, f"predictions/{self.predictions.id}/channels.parquet", repo_type="dataset", revision=self.predictions.revision)
        return pq.ParquetFile(path)

    @lru_cache(maxsize=4)  # noqa: B019
    def _channel_group(self, group: int) -> list[bytes]:
        return self._channels.read_row_group(group, columns=["mask"]).column(0).to_pylist()

    def probability(self, key: Key) -> np.ndarray:
        """The model's building probability on the tile's pixels, SIZE x SIZE in [0, 1]."""
        row = self.predictions._tiles[0][key]  # channels.parquet has the tiles of polygons.parquet in the same order
        group = row // self._channels.metadata.row_group(0).num_rows
        local = row - group * self._channels.metadata.row_group(0).num_rows
        return unpack(self._channel_group(group)[local]).reshape(SIZE, SIZE) / (LEVELS - 1)

    def probability_png(self, key: Key) -> bytes:
        """The probability as the alpha of a white image, for the editor to tint."""
        p = (self.probability(key) * 255).astype(np.uint8)
        rgba = np.dstack([np.full_like(p, 255)] * 3 + [p])
        buf = io.BytesIO()
        Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
        return buf.getvalue()

    # ------------------------------------------------------------ what the editor gets

    def _joined_labels(self, key: Key) -> list[Building]:
        """The tile's labels, each joined with the pieces of the same building on the neighbouring tiles."""
        project, x, y = key
        own = self.labels(key)
        ids = {b.osm_id for b in own}
        pieces: dict[int, list[BaseGeometry]] = defaultdict(list)
        for dx, dy in NEIGHBOURS:
            for b in self.labels((project, x + dx, y + dy)):
                if b.osm_id in ids:
                    pieces[b.osm_id].append(b.geometry)
        out = []
        for b in own:
            if pieces[b.osm_id]:
                joined = shapely.union_all([b.geometry, *pieces[b.osm_id]])
                g = shapely.make_valid(joined).buffer(0)  # a hairline seam left between the pieces closes
                out.append(Building(b.osm_id, g))
                pieces[b.osm_id] = []  # a building with several pieces on the tile is joined once
            else:
                out.append(b)
        return out

    def predicted(self, key: Key) -> list[tuple[BaseGeometry, bool]]:
        """The model's buildings on the tile and its neighbours, with whether they are on the tile itself."""
        project, x, y = key
        out = []
        for dx, dy in [(0, 0), *NEIGHBOURS]:
            k = (project, x + dx, y + dy)
            if k in self.predictions:
                out += [(g, (dx, dy) == (0, 0)) for g in self.predictions.buildings(k)]
        return out

    def signal(self, polygon_px: BaseGeometry, prob: np.ndarray) -> float | None:
        """The mean probability over the pixels of `polygon_px` on the tile, None when it has none there."""
        inside = rasterise([polygon_px], prob.shape, rasterio.Affine.identity())
        return float(prob[inside].mean()) if inside.any() else None

    def payload(self, key: Key, saved: dict[str, Any] | None = None) -> dict[str, Any]:
        """The tile for the editor: labels (the saved ones, if it was reviewed before) and predicted buildings in pixels."""
        m = meta(key)
        to_px = _to_px(m.transform)
        prob = self.probability(key)
        if saved is not None:  # with what the reviewer did to each label
            found = [(Building(f["properties"].get("osm_id") or 0, shape(f["geometry"])), f["properties"].get("status")) for f in saved["features"]]
        else:
            found = [(b, None) for b in self._joined_labels(key)]
        labels = []
        for b, status in found:
            for rings in _rings(affine_transform(b.geometry, to_px)):
                p = _polygon(rings)
                label = {"osm_id": b.osm_id or None, "rings": rings, "signal": None if p is None else self.signal(p, prob)}
                labels.append({**label, "status": status} if status else label)
        predicted = [
            {"rings": rings, "on_tile": on_tile}
            for g, on_tile in self.predicted(key)
            for rings in _rings(regularise(affine_transform(g, to_px)))
        ]
        project, x, y = key
        return {
            "key": key_str(key),
            "size": SIZE,
            "metres_per_px": metres_per_px(m),
            "drone": self.drone(project, metres_per_px(m)[0]),
            "labels": labels,
            "predicted": predicted,
            "neighbours": [[dx, dy] for dx, dy in NEIGHBOURS if (project, x + dx, y + dy) in self.row_of],
        }

    def drone(self, project: int, metres_per_px_z19: float) -> dict[str, Any] | None:
        """The project's drone imagery, looked up once per project."""
        if project not in self._drone:
            self._drone[project] = drone_imagery(self.ds.projects[project]["imagery_url"], metres_per_px_z19)
        return self._drone[project]

    # ------------------------------------------------------------ what the editor sends back

    def _polygons_px(self, features: list[dict[str, Any]]) -> list[BaseGeometry]:
        """The features as polygons, an empty one for a feature with too few points, so they stay in the order sent."""
        return [_polygon(f["rings"]) or Polygon() for f in features]

    def _prediction_mask(self, key: Key, pad: int) -> np.ndarray:
        """The model's buildings on the tile grid padded by `pad` px, from the tile and its neighbours."""
        t = meta(key).transform * rasterio.Affine.translation(-pad, -pad)
        return rasterise([g for g, _ in self.predicted(key)], (SIZE + 2 * pad, SIZE + 2 * pad), t)

    def tile_shift(self, key: Key, features: list[dict[str, Any]]) -> dict[str, Any]:
        """The whole-pixel translation of all labels within +-MAX_SHIFT_M that best matches the model, as `align_shift`
        measures it: tile IoU of labels vs predicted buildings, kept only if it gains MIN_SHIFT_GAIN."""
        m = meta(key)
        px_e, px_n = metres_per_px(m)
        k = math.ceil(MAX_SHIFT_M / min(px_e, px_n))
        polys = self._polygons_px(features)
        pm = self._prediction_mask(key, 0)
        om = rasterise(polys, (SIZE + 2 * k, SIZE + 2 * k), rasterio.Affine.translation(-k, -k))
        surf = _iou_surface(om, pm, k)
        before = surf[k, k]
        if np.isnan(before):
            return {"dx": 0, "dy": 0, "iou_before": None, "iou_after": None}
        a, b = np.unravel_index(np.nanargmax(surf), surf.shape)
        if surf[a, b] - before < MIN_SHIFT_GAIN:
            a, b = k, k
        dx, dy = int(b - k), int(a - k)
        prob = self.probability(key)  # the labels' signals where they end up, so the editor can colour them again
        signals = [self.signal(translate(p, dx, dy), prob) for p in polys]
        return {"dx": dx, "dy": dy, "east_m": dx * px_e, "north_m": -dy * px_n, "iou_before": float(before), "iou_after": float(surf[a, b]), "signals": signals}

    def fit(self, key: Key, feature: dict[str, Any]) -> dict[str, Any]:
        """The whole-pixel translation within +-MAX_SHIFT_M that best lines one label up with the predicted building it
        lies on most (as `label_shift` does), or none when it is not clearly better."""
        label = _polygon(feature["rings"])
        m = meta(key)
        px_e, px_n = metres_per_px(m)
        k = math.ceil(MAX_SHIFT_M / min(px_e, px_n))
        none = {"dx": 0, "dy": 0, "iou_before": None, "iou_after": None}
        if label is None:
            return none
        to_px = _to_px(m.transform)
        found = [affine_transform(g, to_px) for g, _ in self.predicted(key)]
        near = [g for g in found if g.distance(label) <= k]
        if not near:
            return none
        target = max(near, key=lambda g: (label.intersection(g).area, -g.distance(label)))
        x0, y0, x1, y1 = np.array([label.bounds, target.bounds]).T
        col0, row0 = math.floor(min(x0)) - k, math.floor(min(y0)) - k
        w, h = math.ceil(max(x1)) + k - col0, math.ceil(max(y1)) + k - row0
        t = rasterio.Affine.translation(col0, row0)
        pm = rasterise([target], (h, w), t)
        om = rasterise([label], (h + 2 * k, w + 2 * k), t * rasterio.Affine.translation(-k, -k))
        surf = np.nan_to_num(_iou_surface(om, pm, k))
        a, b = np.unravel_index(np.argmax(surf), surf.shape)
        before, after = float(surf[k, k]), float(surf[a, b])
        if after - before < FIT_MIN_GAIN:
            return {**none, "iou_before": before, "iou_after": before}
        return {"dx": int(b - k), "dy": int(a - k), "iou_before": before, "iou_after": after}

    def to_geojson(self, key: Key, features: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """The edited labels as GeoJSON features in lon/lat, cut to the tile. A label the editor drew has no osm_id."""
        m = meta(key)
        out = []
        for f in features:
            p = _polygon(f["rings"])
            if p is None:
                continue
            g = _polygonal(shapely.make_valid(affine_transform(p, _to_lonlat(m.transform))))  # a crossed outline becomes its areas
            g = None if g is None else clip_to_tile(g, m.tile_x, m.tile_y)
            if g is None or g.is_empty:
                continue
            out.append({"type": "Feature", "properties": {"osm_id": f.get("osm_id"), "status": f.get("status")}, "geometry": mapping(g)})
        return out


def labels_path(out: Path, key: Key) -> Path:
    return out / "labels" / f"{'_'.join(map(str, key))}.geojson"
