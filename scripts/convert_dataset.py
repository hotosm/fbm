# converts one version of the HOT building dataset to the Map Inspector layout: a manifest.json and tile files sorted for range reads
# usage: uv run --with pyarrow --with shapely --with huggingface_hub python scripts/convert_dataset.py SOURCE VERSION LABEL OUT [COMMIT]
#   SOURCE   hub:<repo>@<revision>, or a folder holding the old layout's data shards (*.parquet)
#   VERSION  the dataset's version number, 0, 1, 2, ...
#   OUT      writes OUT/manifest.json and OUT/tiles/part-XXXXX.parquet
# the old layout has one row per tile with mask, image, label_geojson and the project's name, country and imagery repeated on every row.
# here a row keeps what is the tile's own (key, split, image, buildings) and the project data moves into the manifest, once.
# the mask column is not read: it is the rasterised label_geojson, so it is redundant
import json, sys, math, warnings
from pathlib import Path
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, shapely
from shapely.geometry import shape

ROW_GROUP, PART_ROWS = 1000, 8000  # a row group is about 17 MB of images; a part is a multiple of it
PAGE_BYTES = 256 * 1024  # a data page holds about fifteen tiles, so reading one tile fetches a page rather than a row group
Z = 19
COLUMNS = ["project_id", "tile_x", "tile_y", "image", "label_geojson", "project_name", "country", "organisation", "imagery_url",
           "bbox_west", "bbox_south", "bbox_east", "bbox_north"]
BUILDING = pa.struct([("osm_id", pa.int64()), ("geometry", pa.binary()), ("is_clipped", pa.bool_())])
SCHEMA = pa.schema([
    ("project_id", pa.int32()), ("tile_x", pa.int32()), ("tile_y", pa.int32()), ("split", pa.string()),
    ("image", pa.binary()), ("image_format", pa.string()), ("labels", pa.list_(BUILDING)),
])

lon = lambda x: x / 2 ** Z * 360 - 180
lat = lambda y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / 2 ** Z))))

def image_format(b):  # sniffed from the bytes, because the files are all named .tif whatever they hold
    if b[:3] == b"\xff\xd8\xff": return "jpeg"
    if b[:8] == b"\x89PNG\r\n\x1a\n": return "png"
    if b[:4] in (b"II*\x00", b"MM\x00*"): return "tiff"
    raise ValueError(f"unknown image format {b[:8]!r}")

def buildings(geojson, x, y):
    # a piece is clipped when one of its points lies on the tile border: the source cut every building to its tile exactly
    w, e, n, s = lon(x), lon(x + 1), lat(y), lat(y + 1)
    out = []
    for f in json.loads(geojson)["features"]:
        if not f["geometry"]: continue
        g = shape(f["geometry"])
        c = shapely.get_coordinates(g)
        clipped = bool((np.abs(c[:, 0] - w) < 1e-9).any() or (np.abs(c[:, 0] - e) < 1e-9).any()
                       or (np.abs(c[:, 1] - n) < 1e-9).any() or (np.abs(c[:, 1] - s) < 1e-9).any())
        out.append({"osm_id": int(f["properties"]["osm_id"]), "geometry": shapely.to_wkb(g), "is_clipped": clipped})
    return out

def sources(spec):
    if spec.startswith("hub:"):
        from huggingface_hub import HfApi, HfFileSystem
        repo, rev = spec[4:].split("@")
        fs = HfFileSystem()
        for f in sorted(p for p in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev) if p.startswith("data/") and p.endswith(".parquet")):
            yield f, (lambda f=f: fs.open(f"datasets/{repo}@{rev}/{f}", "rb"))
    else:
        for f in sorted(Path(spec).glob("*.parquet")):
            yield f.name, (lambda f=f: open(f, "rb"))

def convert(spec):
    parts, projects, keys = [], {}, set()
    for name, opener in sources(spec):
        split = Path(name).name.split("-")[0]
        with opener() as fh:
            pf = pq.ParquetFile(fh)
            have = [c for c in COLUMNS if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=500, columns=have):
                r = batch.to_pydict()
                n = len(r["tile_x"])
                imgs = [i["bytes"] for i in r["image"]]
                for i in range(n):
                    k = (r["project_id"][i], r["tile_x"][i], r["tile_y"][i])
                    if k in keys: raise ValueError(f"duplicate tile {k}")
                    keys.add(k)
                    p = projects.setdefault(k[0], dict(name=r["project_name"][i].strip(), country=r["country"][i], organisation=r["organisation"][i],
                                                       imagery_url=r["imagery_url"][i], tiles=0, bbox=[1e9, 1e9, -1e9, -1e9]))
                    p["tiles"] += 1
                    b = p["bbox"]
                    b[0], b[1] = min(b[0], r["bbox_west"][i]), min(b[1], r["bbox_south"][i])
                    b[2], b[3] = max(b[2], r["bbox_east"][i]), max(b[3], r["bbox_north"][i])
                parts.append(pa.table({
                    "project_id": pa.array(r["project_id"], pa.int32()), "tile_x": pa.array(r["tile_x"], pa.int32()), "tile_y": pa.array(r["tile_y"], pa.int32()),
                    "split": pa.array([split] * n), "image": pa.array(imgs, pa.binary()), "image_format": pa.array([image_format(b) for b in imgs]),
                    "labels": pa.array([buildings(r["label_geojson"][i], r["tile_x"][i], r["tile_y"][i]) for i in range(n)], pa.list_(BUILDING)),
                }, schema=SCHEMA))
        print(f"  read {name}: {sum(len(p) for p in parts)} tiles so far", flush=True)
    t = pa.concat_tables(parts).sort_by([("project_id", "ascending"), ("tile_x", "ascending"), ("tile_y", "ascending")])
    return t, projects

def write(t, projects, version, label, out, repo, revision, commit):
    out = Path(out); (out / "tiles").mkdir(parents=True, exist_ok=True)
    files = []
    for i, start in enumerate(range(0, len(t), PART_ROWS)):
        chunk = t.slice(start, PART_ROWS)
        path = f"tiles/part-{i:05d}.parquet"
        # JPEG does not compress, and the buildings are small, so nothing is compressed: a read is a copy, not a decode.
        # write_batch_size is how often the page size is checked; the default of 1024 rows would make a page of up to 17 MB
        pq.write_table(chunk, out / path, row_group_size=ROW_GROUP, compression="none", use_dictionary=["split", "image_format"],
                       write_page_index=True, data_page_size=PAGE_BYTES, write_batch_size=16)
        first, last = chunk.slice(0, 1).to_pylist()[0], chunk.slice(len(chunk) - 1, 1).to_pylist()[0]
        files.append({"path": path, "rows": len(chunk), "first": [first[k] for k in ("project_id", "tile_x", "tile_y")],
                      "last": [last[k] for k in ("project_id", "tile_x", "tile_y")]})
        print(f"  wrote {path}: {len(chunk)} tiles", flush=True)
    manifest = {
        "format": 2,
        "dataset": {"version": version, "label": label, "repo": repo, "revision": f"v{version}", "commit": commit, "tiles": len(t),
                    # only a hub source is worth recording; a local folder's path means nothing to anyone else
                    **({"converted_from": revision} if revision.startswith("hub:") else {})},
        "projects": {str(k): v for k, v in sorted(projects.items(), key=lambda kv: -kv[1]["tiles"])},
        "tile_files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest

def check(out):
    # what the viewer relies on: sorted keys, no duplicates, row groups of the planned size, and a page index on the image column
    out = Path(out); m = json.loads((out / "manifest.json").read_text())
    prev, rows, problems = None, 0, []
    for f in m["tile_files"]:
        pf = pq.ParquetFile(out / f["path"]); md = pf.metadata
        rows += md.num_rows
        if md.num_rows != f["rows"]: problems.append(f"{f['path']}: manifest says {f['rows']} rows, file has {md.num_rows}")
        if max(md.row_group(i).num_rows for i in range(md.num_row_groups)) > ROW_GROUP: problems.append(f"{f['path']}: row group over {ROW_GROUP}")
        img = next(i for i in range(md.num_columns) if md.row_group(0).column(i).path_in_schema.startswith("image"))
        if not md.row_group(0).column(img).has_offset_index: problems.append(f"{f['path']}: no page index")
        k = pf.read(columns=["project_id", "tile_x", "tile_y"]).to_pandas()
        keys = list(zip(k.project_id, k.tile_x, k.tile_y))
        if keys != sorted(keys): problems.append(f"{f['path']}: not sorted")
        if prev is not None and keys[0] <= prev: problems.append(f"{f['path']}: overlaps the previous file")
        prev = keys[-1]
    if rows != m["dataset"]["tiles"]: problems.append(f"{rows} rows, manifest says {m['dataset']['tiles']}")
    if sum(p["tiles"] for p in m["projects"].values()) != rows: problems.append("project tile counts do not add up")
    return rows, problems

if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    spec, version, label, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    commit = sys.argv[5] if len(sys.argv) > 5 else None  # known once the version is pushed to the hub
    repo = "LundAISociety/hot-building-segmentation"
    print(f"reading {spec}", flush=True)
    table, projects = convert(spec)
    print(f"{len(table)} tiles, {len(projects)} projects", flush=True)
    write(table, projects, version, label, out, repo, spec, commit)
    rows, problems = check(out)
    print("checked:", rows, "tiles,", "OK" if not problems else problems)
    sys.exit(1 if problems else 0)
