"""The golden set on the hub: the editor (a static Hugging Face Space) reads its tiles from a dataset repo and commits the
reviews there, so no server runs.

    uv run golden-set bake --tiles 400     # the first 400 tiles of the queue, ready for the editor, uploaded to REPO
    uv run golden-set pull                 # the reviews committed to REPO as labels/*.geojson, which `export` reads

The repo:

    meta.json               the baked tiles (rank, key, stratum), the set's size, the batch size and the editor's constants
    tiles/<rank>.json       what the editor shows of a tile (TileSource.payload), with the model's buildings unregularised
    images/<p>_<x>_<y>.*    the dataset's image of the tile and of its neighbours
    probability/<p>_<x>_<y>.png   the model's building probability, as the alpha of a white image
    state.json              the batches being reviewed and the tiles reviewed; every change is one commit on top of the
                            commit it was read at, so two editors never both take a batch
    reviews/<batch>.json    the reviews of a batch, committed together with state.json

A reviewer takes BATCH tiles at once (the first ones of the queue nobody has reviewed or holds), reviews them in the
browser, and commits them in one commit. A batch not committed within CLAIM_TTL of being taken goes back to the
queue.
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import NotRequired, TypedDict

from huggingface_hub import (
    HfApi,
    snapshot_download,  # pyright: ignore[reportUnknownVariableType]  # its overloads mention an untyped tqdm
)
from shapely.affinity import affine_transform

from golden import sample
from golden.sample import QueueItem
from golden.tiles import (
    FIT_MIN_GAIN,
    NEIGHBOURS,
    SIZE,
    Edited,
    TileSource,
    labels_path,
    meta,
    outline_rings,
    parse_key,
    px_transform,
    to_geojson,
)
from pipeline.layout import open_dataset

REPO = "LundAISociety/hot-golden-set"
BATCH = 10  # tiles a reviewer takes and commits at once
CLAIM_TTL = 180  # min a batch stays its reviewer's; then the tiles not committed go back to the queue
MAX_SHIFT_M = 6.0  # the shift search of the old align_shift step, kept in the queue's metadata for the reviews already made with it
MIN_SHIFT_GAIN = 0.02


class ReviewedTile(TypedDict):
    """A tile as a reviewer committed it."""

    key: str
    rank: int
    status: str  # accepted or rejected
    reviewed_at: str
    note: NotRequired[str]
    features: list[Edited]  # in the tile's pixels


class Batch(TypedDict):
    """reviews/<batch>.json"""

    reviewer: str
    batch: int
    tiles: list[ReviewedTile]


def file_name(key: tuple[int, int, int]) -> str:
    return "_".join(map(str, key))


def bake_tile(source: TileSource, item: QueueItem, stage: Path) -> None:
    """Write tiles/<rank>.json and the tile's images to `stage`."""
    key = parse_key(item["key"])
    project, x, y = key
    payload = source.payload(key)
    to_px = px_transform(meta(key).transform)
    images = {}
    for dx, dy in [(0, 0), *NEIGHBOURS]:
        k = (project, x + dx, y + dy)
        if (dx, dy) != (0, 0) and [dx, dy] not in payload["neighbours"]:
            continue
        name = f"images/{file_name(k)}"
        found = list((stage / "images").glob(f"{file_name(k)}.*"))
        if found:
            name += found[0].suffix
        else:
            body = source.image(k)
            if body is None:
                continue
            name += ".png" if body.startswith(b"\x89PNG") else ".jpg"
            (stage / name).write_bytes(body)
        images[f"{dx},{dy}"] = name
    probability = f"probability/{file_name(key)}.png"
    (stage / probability).write_bytes(source.probability_png(key))
    tile: dict[str, object] = {
        **payload,
        "rank": item["rank"],
        "stratum": item["stratum"],
        "status": None,
        "note": "",
        "images": images,
        "probability": probability,
        # shift and fit match the labels to the model's buildings as they are, not regularised as they are shown
        "predicted_raw": [rings for g, _ in source.predicted(key) for rings in outline_rings(affine_transform(g, to_px))],
    }
    (stage / "tiles" / f"{item['rank']}.json").write_text(json.dumps(tile, separators=(",", ":")) + "\n")


def bake(out: Path, repo: str, tiles: int, n: int, stage: Path, upload: bool = True) -> None:
    """Bake the first `tiles` tiles of the queue in `out` into `stage`, and upload them to `repo`."""
    items, queue_meta = sample.read_queue(out)
    for d in ("tiles", "images", "probability"):
        (stage / d).mkdir(parents=True, exist_ok=True)
    todo = [it for it in items[:tiles] if not (stage / "tiles" / f"{it['rank']}.json").exists()]
    if todo:
        print(f"opening {queue_meta['dataset']}…", file=sys.stderr)
        source = TileSource(open_dataset(queue_meta["dataset"]), queue_meta["predictions"])
        for i, item in enumerate(todo, 1):
            bake_tile(source, item, stage)
            print(f"\rbaked {i}/{len(todo)} tiles", end="", file=sys.stderr)
        print(file=sys.stderr)
    baked = sorted(int(p.stem) for p in (stage / "tiles").glob("*.json"))
    hub_meta: dict[str, object] = {
        "dataset": queue_meta["dataset"],
        "predictions": queue_meta["predictions"],
        "n": n,
        "batch": BATCH,
        "claim_ttl_min": CLAIM_TTL,
        "size": SIZE,
        "max_shift_m": MAX_SHIFT_M,
        "min_shift_gain": MIN_SHIFT_GAIN,
        "fit_min_gain": FIT_MIN_GAIN,
        "tiles": [{"rank": r, "key": items[r]["key"], "stratum": items[r]["stratum"]} for r in baked],
        "baked_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (stage / "meta.json").write_text(json.dumps(hub_meta, indent=1) + "\n")
    print(f"{len(baked)} tiles baked in {stage}", file=sys.stderr)
    if not upload:
        return
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=repo,
        repo_type="dataset",
        folder_path=stage,
        allow_patterns=["meta.json", "tiles/*", "images/*", "probability/*"],
        commit_message=f"bake {len(baked)} tiles",
    )
    if not api.file_exists(repo, "state.json", repo_type="dataset"):  # never replaced: it holds the reviewers' progress
        state: dict[str, object] = {"claims": {}, "reviewed": {}, "next_batch": 0}
        api.upload_file(path_or_fileobj=json.dumps(state, indent=1).encode(), path_in_repo="state.json", repo_id=repo, repo_type="dataset", commit_message="start the golden set")
    print(f"uploaded to https://huggingface.co/datasets/{repo}", file=sys.stderr)


def pull(out: Path, repo: str) -> int:
    """Write the reviews committed to `repo` to `out` as the local editor did (labels/*.geojson, reviews.jsonl); returns how many are new."""
    items, queue_meta = sample.read_queue(out)
    folder = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=["reviews/*.json"]))
    log = out / "reviews.jsonl"
    logged: set[tuple[str, str]] = {(r["key"], r["reviewed_at"]) for r in map(json.loads, log.read_text().splitlines())} if log.exists() else set()
    new = 0
    for path in sorted((folder / "reviews").glob("*.json"), key=lambda p: int(p.stem)):
        batch: Batch = json.loads(path.read_text())
        for t in batch["tiles"]:
            if (t["key"], t["reviewed_at"]) in logged:
                continue
            key = parse_key(t["key"])
            props: dict[str, object] = {
                "key": t["key"],
                "rank": t["rank"],
                "stratum": items[t["rank"]]["stratum"],
                "status": t["status"],
                "note": t.get("note", ""),
                "reviewer": batch["reviewer"],
                "reviewed_at": t["reviewed_at"],
                "dataset": queue_meta["dataset"],
                "batch": batch["batch"],
            }
            features = to_geojson(key, t["features"]) if t["status"] == "accepted" else []
            p = labels_path(out, key)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"type": "FeatureCollection", "properties": props, "features": features}) + "\n")
            with log.open("a") as f:
                f.write(json.dumps({**props, "labels": len(features)}) + "\n")
            logged.add((t["key"], t["reviewed_at"]))
            new += 1
    return new
