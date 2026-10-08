# temporary slippy-map viewer that stitches a project's dataset tiles back into a map, to judge labels in context
# usage: uv run python mosaic_server.py [PORT]    then open http://localhost:PORT and pick a dataset and project from the dropdowns
# datasets: "Original" (hotosm/vhr-building-segmentation) and "Filtered" (LundAISociety/hot-building-segmentation, a tile subset
# with corrected masks/labels); imagery and probe scores are shared, only the GT and the set of tiles differ
# layers: OpenAerialMap source imagery, dataset imagery (nodata transparent), GT (one colour per building), and the vit7b/sat/cnxl probe consensus;
# OSM underneath for context. clicking a GT building asks the server which OSM polygon is there (one small request, no
# vector data is sent up front) and shows its mean consensus score plus Google Earth / OpenStreetMap links
# models: every parquet in outputs/mosaic_channels/ (written by dinov3-hot's scripts/channels_pack.py and asym_infer.py) is offered in a Model dropdown, and its channels
# (4-bit, 128 px, one fixed-size-binary column each, keyed by the original dataset's `row`) become overlay layers, read per project on first use
import io, sys, json, shapely, threading, warnings, numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
from functools import lru_cache
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
from huggingface_hub import HfApi, hf_hub_download
from matplotlib import colormaps
from PIL import Image
from rasterio.features import rasterize
from rasterio.io import MemoryFile
from rasterio.transform import from_bounds

warnings.filterwarnings("ignore", module="rasterio")
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
REPOS = {"original": ("Original dataset", "hotosm/vhr-building-segmentation"), "filtered": ("Filtered", "LundAISociety/hot-building-segmentation")}
AUD, T = ["vit7b", "sat", "cnxl"], 256
TOL = 3  # px: border runs whose ends both match within TOL are drawn as one mask; on p29145 crossings 1 merges 68%, 2 88%, 3 91%, the rest are mostly steep slanted edges
CH = Path("outputs/mosaic_channels")
KEEP = 3  # (dataset, project) pairs kept in memory; the largest (17k tiles) holds ~2 GB of image bytes

tok = lambda b: np.frombuffer(b, np.uint8).reshape(32, 32) / 255
per = {m: pq.read_table(f"outputs/encoder_probe_full/{m}.parquet", columns=["row", "probs"]).to_pandas().set_index("row").probs for m in AUD}
meta = pq.read_table(f"outputs/encoder_probe_full/{AUD[0]}.parquet", columns=["row", "tile_id", "project_id", "project_name", "country"]).to_pandas()
meta[["x", "y"]] = meta.tile_id.str.split("-", expand=True)[[1, 2]].astype(int)  # all tile ids are OAM-x-y-19

class Dataset:
    def __init__(self, key):
        self.key, (self.label, self.repo) = key, REPOS[key]
        # the filtered repo also holds embeddings/ and corrections/ parquets; only data/ has tiles (the original's are all under data/ too)
        files = sorted(s.rfilename for s in HfApi().dataset_info(self.repo).siblings if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet"))
        self.pfs = [pq.ParquetFile(hf_hub_download(self.repo, f, repo_type="dataset")) for f in files]
        self.offsets = np.cumsum([0] + [pf.metadata.num_rows for pf in self.pfs])
        # probe rows index the original dataset; map them to this dataset's rows through (project, tile id), dropping removed tiles
        if key == "original":
            self.rows = dict(zip(zip(meta.project_id.astype(int), meta.tile_id), meta.row))
        else:
            ids = pd.concat([pf.read(columns=["project_id", "tile_id"]).to_pandas() for pf in self.pfs], ignore_index=True)
            self.rows = {(int(p), t): i for i, (p, t) in enumerate(zip(ids.project_id, ids.tile_id))}
        self.d = meta.assign(drow=[self.rows.get((int(p), t), -1) for p, t in zip(meta.project_id, meta.tile_id)])
        self.d = self.d[self.d.drow >= 0]
        self.projects = [{"id": int(p), "tiles": len(g), "country": g.country.iloc[0], "name": g.project_name.iloc[0].strip()}
                         for p, g in sorted(self.d.groupby("project_id"), key=lambda t: -len(t[1]))]

ds_lock = threading.Lock()
_datasets = {}

def dataset(key):  # loaded on first use, since the filtered repo's parquets are a second multi-GB download
    with ds_lock:
        if key not in _datasets:
            _datasets[key] = Dataset(key)
        return _datasets[key]

# each project has exactly one OpenAerialMap source; its {z}/{x}/{y} url redirects to TiTiler, which cuts tiles from the
# original GeoTIFF at any zoom, so the map can show the source at its native resolution rather than the dataset's z19 tiles
OAM = pd.concat([pf.read(columns=["project_id", "imagery_url"]).to_pandas() for pf in dataset("original").pfs]).groupby("project_id").imagery_url.first()
lon = lambda x: x / 2 ** 19 * 360 - 180
lat = lambda y: float(np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * y / 2 ** 19)))))

class Project:
    def __init__(self, ds, pid):
        D = dataset(ds); pfs, offsets = D.pfs, D.offsets
        d = D.d[D.d.project_id == pid]
        assert len(d), f"no tiles for project {pid} in {ds}"
        # (x, y) -> row within this project only: tile ids repeat across projects with different imagery
        self.row = {(int(x), int(y)): int(r) for x, y, r in zip(d.x, d.y, d.drow)}
        self.tile_id = dict(zip(zip(d.x.astype(int), d.y.astype(int)), d.tile_id))
        self.prow = {(int(x), int(y)): int(r) for x, y, r in zip(d.x, d.y, d.row)}  # the original dataset's row, which the model parquets are keyed by
        self.c = {r: np.mean([tok(per[m][pr]) for m in AUD], 0) for r, pr in zip(d.drow, d.row)}
        # preload the image/mask bytes, one read per row group: reading a whole ~1k-image row group per tile request
        # would make every map pan take minutes
        self.bytes, want = {}, pd.Series(sorted(d.drow))
        for fi, rows in want.groupby(np.searchsorted(offsets, want, side="right") - 1):
            st = np.cumsum([0] + [pfs[fi].metadata.row_group(k).num_rows for k in range(pfs[fi].num_row_groups)])
            local = rows - offsets[fi]
            for k, rs in local.groupby(np.searchsorted(st, local, side="right") - 1):
                t = pfs[fi].read_row_group(int(k), columns=["image", "mask", "label_geojson"])
                for r in rs:
                    x = t.slice(int(r - st[k]), 1).to_pylist()[0]
                    self.bytes[int(r + offsets[fi])] = x["image"]["bytes"], x["mask"]["bytes"], x["label_geojson"]
        xs, ys = d.x.to_numpy(), d.y.to_numpy()
        # open on the tile nearest the median, since the project's clusters may leave the bbox centre empty
        cx, cy = min(self.row, key=lambda t: abs(t[0] - np.median(xs)) + abs(t[1] - np.median(ys)))
        self.info = {"dataset": ds, "project": pid, "tiles": len(d), "tile_xy": [[int(x), int(y)] for x, y in zip(xs, ys)], "imagery_url": OAM[pid], "center": [lat(cy + .5), lon(cx + .5)],
                     "bounds": [[lat(ys.max() + 1), lon(xs.min())], [lat(ys.min()), lon(xs.max() + 1)]]}
        print(f"{ds} project {pid}: {len(d)} tiles loaded")
        self._colors, self._color_lock = None, threading.Lock()

    def colors(self):  # {(osm_type, osm_id): index into POOL}, no two buildings within NEAR px of each other sharing one
        # coloured for the whole project at once, since a per-tile choice couldn't agree across tile borders; built on first
        # use so that the other layers don't wait for it
        with self._color_lock:
            if self._colors is None:
                self._colors = colour_buildings(self.bytes)
            return self._colors

load_lock = threading.Lock()  # one loader at a time; the map fires dozens of tile requests at once for a fresh project

@lru_cache(maxsize=KEEP)
def _project(ds, pid):
    return Project(ds, pid)

def project(ds, pid):
    with load_lock:
        return _project(ds, pid)

def model_channels(name):  # {channel: description} of a packed-channels parquet: its fixed-size-binary columns, described by the file's schema metadata
    sch = pq.read_schema(CH / f"{name}.parquet"); md = {k.decode(): v.decode() for k, v in (sch.metadata or {}).items()}
    return {f.name: md.get(f.name, "") for f in sch if pa.types.is_fixed_size_binary(f.type)}

def models():  # read fresh on every call, so a model that finishes while the server runs shows up on reload
    return [{"key": f.stem, "channels": [{"name": c, "desc": d} for c, d in model_channels(f.stem).items()]} for f in sorted(CH.glob("*.parquet"))]

@lru_cache(maxsize=None)
def known_channels(name):  # validates tile requests without re-reading the schema each time; a rewritten file needs a server restart to change its channels
    return model_channels(name)

@lru_cache(maxsize=KEEP)
def _channels(name, ds, pid):  # the model's rows for one project: only the project's own rows are read, not the whole 72k
    return pq.read_table(CH / f"{name}.parquet", filters=[("row", "in", sorted(_project(ds, pid).prow.values()))]).to_pandas().set_index("row")

def channels(name, ds, pid):
    project(ds, pid)
    with load_lock:
        return _channels(name, ds, pid)

NEAR = 2  # px: buildings closer than this count as neighbours for colouring

def colour_buildings(rows):  # greedy colouring of the buildings' adjacency graph, most-connected first, least-used free colour
    keys, geoms = [], []
    for _, _, gj in rows.values():
        for f in json.loads(gj)["features"]:
            if f["geometry"]:
                keys.append((f["properties"]["osm_type"], f["properties"]["osm_id"])); geoms.append(json.dumps(f["geometry"]))
    geoms = shapely.from_geojson(geoms)
    ids = {k: i for i, k in enumerate(dict.fromkeys(keys))}
    own = np.array([ids[k] for k in keys])
    # the tiles clip a building into pieces, so neighbours are found between pieces (of different buildings)
    a, b = shapely.STRtree(geoms).query(geoms, predicate="dwithin", distance=NEAR * 360 / 2 ** 27)
    a, b = own[a], own[b]
    nb = [set() for _ in ids]
    for i, j in zip(a[a != b], b[a != b]):
        nb[i].add(j)
    col, used = {}, np.zeros(len(POOL), int)
    for i in sorted(range(len(nb)), key=lambda i: -len(nb[i])):
        taken = np.bincount([col[j] for j in nb[i] if j in col], minlength=len(POOL))
        free = np.flatnonzero(taken == taken.min())  # no free colour left only in the rare dense knot; then the least-clashing
        col[i] = free[np.argmin(used[free])]; used[col[i]] += 1
    return {k: int(col[i]) for k, i in ids.items()}

def decode(b):
    with MemoryFile(b) as m, m.open() as s:
        return s.read()

@lru_cache(maxsize=4096)
def mask(ds, pid, x, y):  # (256, 256) bool GT of tile (x, y), all False where the project has no tile
    p = project(ds, pid); r = p.row.get((x, y))
    return decode(p.bytes[r][1])[0] > 0 if r is not None else np.zeros((T, T), bool)

def runs(v):  # [(start, end)] of the True runs in a 1-D bool array, ends inclusive
    d = np.diff(np.r_[0, v.astype(np.int8), 0])
    return zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1)

def unmatched(v, w):  # pixels of v's runs that have no run in w with both ends within TOL px, i.e. no continuation across the border
    ws, out = list(runs(w)), np.zeros_like(v)
    for s, e in runs(v):
        if not any(abs(s - s2) <= TOL and abs(e - e2) <= TOL for s2, e2 in ws):
            out[s:e + 1] = True
    return out

def overlay(get, x, y, rgb):  # translucent fill plus an opaque 1 px edge for the mask get(x, y)
    # the edge is taken with the 8 neighbouring tiles as context, so a building crossing a tile border isn't split by an
    # outline along it; the border is only outlined where a run of mask pixels has no same-size (+-TOL px) run facing it
    big = np.block([[get(x + i, y + j) for i in (-1, 0, 1)] for j in (-1, 0, 1)])
    m, a, b = big[T:2 * T, T:2 * T], T, 2 * T
    edge = m & ~(big[a - 1:b - 1, a:b] & big[a + 1:b + 1, a:b] & big[a:b, a - 1:b - 1] & big[a:b, a + 1:b + 1])
    edge[0] |= unmatched(m[0], big[a - 1, a:b]); edge[-1] |= unmatched(m[-1], big[b, a:b])
    edge[:, 0] |= unmatched(m[:, 0], big[a:b, a - 1]); edge[:, -1] |= unmatched(m[:, -1], big[a:b, b])
    out = np.zeros((T, T, 4), np.uint8); out[m] = (*rgb, 110); out[edge] = (*rgb, 235)
    return out

def png(a):
    buf = io.BytesIO(); Image.fromarray(a).save(buf, format="PNG"); return buf.getvalue()

EMPTY = png(np.zeros((1, 1, 4), np.uint8))

@lru_cache(maxsize=4096)
def labels(ds, pid, x, y):  # (256, 256) index of the tile's label_geojson polygon per pixel (0 = none) and [(osm_type, osm_id)]
    # the polygons rasterised over the tile bounds reproduce the dataset mask exactly (IoU 1.0 on sampled tiles), so a
    # click resolves on the same pixels that are drawn; polygons are clipped per tile, so one building spans several tiles
    p = project(ds, pid); r = p.row.get((x, y))
    fs = [f for f in json.loads(p.bytes[r][2])["features"] if f["geometry"]] if r is not None else []
    if not fs:
        return None, []
    lab = rasterize([(f["geometry"], i + 1) for i, f in enumerate(fs)], (T, T), dtype="int32",
                    transform=from_bounds(lon(x), lat(y + 1), lon(x + 1), lat(y), T, T))
    return lab, [(f["properties"]["osm_type"], f["properties"]["osm_id"]) for f in fs]

def building(ds, pid, lt, ln):  # the dataset tile under (lat, lon) and, if any, the OSM building there: its pieces across tiles,
    # mean consensus over its pixels, centroid
    X = (ln + 180) / 360 * 2 ** 19 * T
    Y = (1 - np.arcsinh(np.tan(np.radians(lt))) / np.pi) / 2 * 2 ** 19 * T
    x, y = int(X // T), int(Y // T)
    lab, ids = labels(ds, pid, x, y)
    tid = project(ds, pid).tile_id.get((x, y))  # None outside the project's tiles
    if lab is None or not (i := lab[int(Y % T), int(X % T)]):
        return {"hit": False, "tile_id": tid}
    key, p = ids[i - 1], project(ds, pid)
    # flood over neighbouring tiles holding a piece with the same osm id; capped, since buildings span a handful of tiles
    todo, seen, px, sc = [(x, y)], {(x, y)}, [], []
    while todo and len(seen) < 64:
        tx, ty = todo.pop()
        lab, ids = labels(ds, pid, tx, ty)
        m = np.isin(lab, [k + 1 for k, v in enumerate(ids) if v == key]) if lab is not None else None
        if m is None or not m.any():
            continue
        yy, xx = np.nonzero(m)
        px.append(np.c_[tx * T + xx + .5, ty * T + yy + .5])
        sc.append(np.kron(p.c[p.row[(tx, ty)]], np.ones((8, 8)))[m])
        for n in ((tx + dx, ty + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            if n not in seen:
                seen.add(n); todo.append(n)
    cx, cy = np.concatenate(px).mean(0) / T
    typ = "relation" if key[0].startswith("rel") else "way"  # osm_type is e.g. ways_poly
    return {"hit": True, "tile_id": tid, "osm_type": typ, "osm_id": key[1], "score": round(float(np.concatenate(sc).mean()), 3),
            "lat": lat(cy), "lon": lon(cx), "pixels": int(sum(len(a) for a in px))}
def oklch(L, C, h):  # sRGB bytes of an OKLCH colour, clipped to gamut
    a, b = C * np.cos(np.radians(h)), C * np.sin(np.radians(h))
    lms = (L + np.array([.3963377774 * a + .2158037573 * b, -.1055613458 * a - .0638541728 * b, -.0894841775 * a - 1.2914855480 * b])) ** 3
    rgb = np.array([[4.0767416621, -3.3077115913, .2309699292], [-1.2684380046, 2.6097574011, -.3413193965],
                    [-.0041960863, -.7034186147, 1.7076147010]]) @ lms
    rgb = np.clip(rgb, 0, 1)
    return (np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055) * 255).round().astype(np.uint8)

# GT buildings are coloured from 5 hues at equal OKLCH lightness, assigned so that neighbours differ (see colour_buildings),
# without one colour looking brighter than the rest
POOL = np.array([oklch(.85, .16, h) for h in (95, 145, 200, 300, 30)])
MAGMA = (colormaps["magma"](np.linspace(0, 1, 256)) * 255).astype(np.uint8)
# one colormap per channel kind, so the layers can be told apart when stacked; unknown channels get magma
LUTS = {c: (colormaps[n](np.linspace(0, 1, 256)) * 255).astype(np.uint8) for c, n in {"mask": "magma", "boundary": "viridis", "contact": "autumn"}.items()}

@lru_cache(maxsize=4096)
def tile(ds, pid, layer, x, y):
    p = project(ds, pid); r = p.row.get((x, y))
    if r is None:
        return EMPTY
    if layer == "rgb":  # the 4th band is alpha, so nodata stays transparent and OSM shows through
        return png(decode(p.bytes[r][0]).transpose(1, 2, 0))
    if layer == "gt":
        a = overlay(lambda x, y: mask(ds, pid, x, y), x, y, tuple(POOL[0]))
        lab, ids = labels(ds, pid, x, y)  # mask pixels outside every label polygon keep the first colour
        if lab is not None:
            c = p.colors(); col = POOL[[c[k] for k in ids]]
            m = lab > 0; a[m, :3] = col[lab[m] - 1]
        return png(a)
    if layer == "pred":  # magma with alpha rising with probability, so background stays see-through
        v = (np.kron(p.c[r], np.ones((8, 8))) * 255).astype(np.uint8)
        a = MAGMA[v].copy(); a[..., 3] = (v * .8).astype(np.uint8)
        return png(a)
    if layer.startswith("ch~"):  # ch~<model>~<channel>: a model's packed channel, bilinear to the tile size, alpha rising with probability
        _, name, ch = layer.split("~")
        if ch not in known_channels(name):
            raise KeyError(f"{name} has no channel {ch}")
        t = channels(name, ds, pid); pr = p.prow[(x, y)]
        if pr not in t.index:
            return EMPTY
        b = np.frombuffer(t.at[pr, ch], np.uint8); side = int((2 * len(b)) ** .5)
        q = np.stack([b >> 4, b & 15], -1).reshape(side, side)
        v = np.asarray(Image.fromarray((q * 17).astype(np.uint8)).resize((T, T), Image.BILINEAR))  # 15 * 17 = 255
        a = LUTS.get(ch, MAGMA)[v].copy(); a[..., 3] = (v * .8).astype(np.uint8)
        return png(a)
    raise KeyError(layer)

PAGE = """<!doctype html><meta charset="utf-8"><title>Project mosaic</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#map{height:100%;margin:0}#ctl{position:absolute;z-index:1000;top:10px;left:50px;max-width:calc(100% - 290px);background:#fff;padding:3px 5px;
border-radius:4px;font:12px system-ui;display:flex;gap:6px;align-items:center;box-shadow:0 1px 4px #0004}
#proj,#ds,#model{max-width:22em;font:inherit}#status{color:#666}#status:empty{display:none}</style>
<div id="map"></div>
<div id="ctl"><label for="ds">Dataset:</label><select id="ds"></select><label for="proj">Project:</label><select id="proj"></select><label for="model">Model:</label><select id="model"></select><span id="status"></span></div>
<script>
// dataset, project, model and map view (zoom, centre) live in the URL hash so a view can be shared or reloaded; switching either
// dataset or project reloads the page, which rebuilds the layers for the new project's bounds. the view is kept across a
// dataset switch but dropped for another project, whose tiles are elsewhere. a project the chosen dataset dropped falls
// back to its first one. switching model only swaps its channel layers in the layer control, with no reload
const $ = id => document.getElementById(id), h = new URLSearchParams(location.hash.slice(1));
const go = (ds, project) => {
  const keep = project == h.get("project") ? `&z=${h.get("z")}&lat=${h.get("lat")}&lon=${h.get("lon")}` : "";
  const mdl = h.get("model") ? `&model=${h.get("model")}` : "";
  location.hash = `dataset=${ds}&project=${project}${keep}${mdl}`; location.reload();
};
fetch("/api/datasets").then(r => r.json()).then(dss => {
  $("ds").replaceChildren(...dss.map(d => new Option(d.label, d.key)));
  $("ds").value = dss.some(d => d.key === h.get("dataset")) ? h.get("dataset") : dss[0].key;
  $("status").textContent = "loading dataset…";
  return fetch(`/api/projects?dataset=${$("ds").value}`).then(r => r.json());
}).then(ps => {
  $("proj").replaceChildren(...ps.map(p => new Option(`p${p.id} · ${p.country} · ${p.tiles} tiles · ${p.name}`, p.id)));
  $("proj").value = ps.some(p => p.id == h.get("project")) ? h.get("project") : ps[0].id;
  $("ds").onchange = () => go($("ds").value, $("proj").value);
  $("proj").onchange = () => go($("ds").value, $("proj").value);
  $("status").textContent = "loading project…";
  return Promise.all([fetch(`/api/info?dataset=${$("ds").value}&project=${$("proj").value}`).then(r => r.json()),
                      fetch("/api/models").then(r => r.json())]);
}).then(([info, models]) => {
  $("status").textContent = "";
  const map = L.map("map", { maxZoom: 22, minZoom: 16 });
  const [z, lt, ln] = ["z", "lat", "lon"].map(k => parseFloat(h.get(k)));
  // the saved view only applies to the project it was saved for; a shared link with a stale project falls back to the centre
  const saved = h.get("project") == info.project && [z, lt, ln].every(Number.isFinite);
  map.setView(saved ? [lt, ln] : info.center, saved ? z : 18);
  let model = models.some(m => m.key === h.get("model")) ? h.get("model") : models.length ? models[0].key : null;
  const save = () => { const c = map.getCenter(); h.set("dataset", info.dataset); h.set("project", info.project); model && h.set("model", model);
    h.set("z", map.getZoom()); h.set("lat", c.lat.toFixed(6)); h.set("lon", c.lng.toFixed(6));
    history.replaceState(null, "", "#" + h); };
  map.on("moveend", save); save();
  // fixed zIndex per layer, so toggling one on doesn't stack it above the masks
  const o = z => ({ minZoom: 16, maxZoom: 22, minNativeZoom: 19, maxNativeZoom: 19, bounds: info.bounds, zIndex: z });
  // OSM's tile policy blocks requests without a Referer, and Cloudflare serves this page with referrer-policy: same-origin,
  // which would strip it; send just the origin to the OSM tile server
  const osm = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 22, maxNativeZoom: 19, zIndex: 1,
    referrerPolicy: "strict-origin-when-cross-origin", attribution: "© OpenStreetMap" }).addTo(map);
  const oam = L.tileLayer(info.imagery_url, { maxZoom: 22, zIndex: 2, bounds: info.bounds, attribution: "© OpenAerialMap" }).addTo(map);
  const lay = (n, z) => L.tileLayer(`/tile/${info.dataset}/${info.project}/${n}/{x}/{y}.png`, o(z));
  const rgb = lay("rgb", 3), pred = lay("pred", 4), gt = lay("gt", 5).addTo(map);
  const ctl = L.control.layers(null, { "OSM": osm, "OpenAerialMap": oam, "dataset imagery": rgb, "consensus prediction": pred,
                                       "GT": gt }, { collapsed: false }).addTo(map);
  // the selected model's channels, one overlay each. a switch keeps the channels that were on (by name) and swaps in the new model's;
  // the first model shows its mask until the user chooses otherwise
  const ml = {};
  let first = true;
  const setModel = key => {
    const on = new Set(first ? ["mask"] : Object.keys(ml).filter(c => map.hasLayer(ml[c])));
    first = false;
    for (const c in ml) { ctl.removeLayer(ml[c]); map.removeLayer(ml[c]); delete ml[c]; }
    model = key; save();
    for (const c of (models.find(m => m.key === key) || { channels: [] }).channels) {
      ml[c.name] = L.tileLayer(`/tile/${info.dataset}/${info.project}/ch~${key}~${c.name}/{x}/{y}.png`, o(4));
      ctl.addOverlay(ml[c.name], `${key} · ${c.name}${c.desc ? ` (${c.desc})` : ""}`);
      on.has(c.name) && ml[c.name].addTo(map);
    }
  };
  $("model").replaceChildren(...models.map(m => new Option(m.key, m.key)));
  if (model) $("model").value = model;
  $("model").onchange = () => setModel($("model").value);
  setModel(model);
  // camera distance roughly matching the Leaflet view: ~250 m at z19, doubling per zoom level out
  const earth = (lat, lon, z) => `https://earth.google.com/web/@${lat.toFixed(7)},${lon.toFixed(7)},0a,${Math.round(250 * 2 ** (19 - z))}d,35y,0h,0t,0r`;
  // one popup for every click: the score only on a building, the tile id only on a dataset tile; the links go to the
  // building (its centroid and OSM object) when one was hit, otherwise to the clicked point
  // the clicked dataset tile is tinted white with a white border, so it's clear which tile the tile id belongs to; the
  // hovered one gets just the border. the rectangles are non-interactive so clicks reach the map, and the click one goes
  // away with the popup
  const lonOf = x => x / 2 ** 19 * 360 - 180, latOf = y => Math.atan(Math.sinh(Math.PI * (1 - 2 * y / 2 ** 19))) * 180 / Math.PI;
  const tileAt = ll => [Math.floor((ll.lng + 180) / 360 * 2 ** 19),
                        Math.floor((1 - Math.asinh(Math.tan(ll.lat * Math.PI / 180)) / Math.PI) / 2 * 2 ** 19)];
  const rect = ([x, y], style) => L.rectangle([[latOf(y + 1), lonOf(x)], [latOf(y), lonOf(x + 1)]],
    { color: "#fff", fillColor: "#fff", interactive: false, ...style }).addTo(map);
  // the server sends the project's tile coordinates, so hovering needs no request
  const tiles = new Set(info.tile_xy.map(t => t.join()));
  let mark = null, hover = null, hoverKey = null;
  map.on("mousemove", ev => {
    const t = tileAt(ev.latlng), k = tiles.has(t.join()) ? t.join() : null;
    if (k === hoverKey) return;
    hover && hover.remove(); hover = k && rect(t, { weight: 2, opacity: .9, fillOpacity: 0 }); hoverKey = k;
  });
  map.on("mouseout", () => { hover && hover.remove(); hover = null; hoverKey = null; });
  map.on("popupclose", () => { mark && mark.remove(); mark = null; });
  map.on("click", ev => {
    fetch(`/api/building?dataset=${info.dataset}&project=${info.project}&lat=${ev.latlng.lat}&lon=${ev.latlng.lng}`).then(r => r.json()).then(b => {
      const [lat, lon] = b.hit ? [b.lat, b.lon] : [ev.latlng.lat, ev.latlng.lng];
      const osm = `https://osmapp.org/${b.hit ? `${b.osm_type}/${b.osm_id}` : ""}#20.00/${lat.toFixed(6)}/${lon.toFixed(6)}`;
      L.popup().setLatLng(ev.latlng).setContent([
        b.hit && `<b>Consensus prediction: ${b.score.toFixed(2)}</b>`,
        b.tile_id && `Tile id: ${b.tile_id}`,
        `<a target="_blank" rel="noopener" href="${earth(lat, lon, 20)}">Show on Google Earth</a>`,
        `<a target="_blank" rel="noopener" href="${osm}">Show on OpenStreetMap</a>`].filter(Boolean).join("<br>")).openOn(map);
      // after openOn, which closes the previous popup and with it the previous mark
      mark && mark.remove(); mark = null;
      if (b.tile_id) {
        mark = rect(tileAt(ev.latlng), { weight: 2, opacity: .9, fillOpacity: .15 });
      }
    });
  });
});
</script>"""

def dsname(q):  # the dataset key of a request, the original by default
    k = q.get("dataset", "original")
    if k not in REPOS:
        raise KeyError(f"unknown dataset {k}")
    return k

class H(BaseHTTPRequestHandler):
    def send(self, code, body, ctype):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        try:
            self.end_headers(); self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # the browser dropped a request it no longer needs (pan/zoom, page change)
            pass

    def do_GET(self):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if u.path == "/api/datasets":
                return self.send(200, json.dumps([{"key": k, "label": v[0]} for k, v in REPOS.items()]).encode(), "application/json")
            if u.path == "/api/projects":
                return self.send(200, json.dumps(dataset(dsname(q)).projects).encode(), "application/json")
            if u.path == "/api/models":
                return self.send(200, json.dumps(models()).encode(), "application/json")
            if u.path == "/api/building":
                b = building(dsname(q), int(q["project"]), float(q["lat"]), float(q["lon"]))
                return self.send(200, json.dumps(b).encode(), "application/json")
            if u.path == "/api/info":
                return self.send(200, json.dumps(project(dsname(q), int(q["project"])).info).encode(), "application/json")
            if u.path.startswith("/tile/"):  # /tile/<dataset>/<project>/<layer>/<x>/<y>.png at z19
                _, _, ds, pid, layer, x, y = u.path.removesuffix(".png").split("/")
                return self.send(200, tile(dsname({"dataset": ds}), int(pid), layer, int(x), int(y)), "image/png")
            self.send(404, b"not found", "text/plain")
        except (KeyError, ValueError, AssertionError) as e:
            self.send(400, str(e).encode(), "text/plain")

    def log_message(self, *a):
        pass

# bound to localhost only: the page exposes dataset images and there's no auth
print(f"http://localhost:{PORT}")
ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
