"""Make a golden validation set: tiles picked in a fixed order, whose labels a human corrects one by one.

    uv run golden-set sample                     # the queue: the train/validation tiles with drone imagery, in the order they are picked
    uv run golden-set serve --n 200              # the editor: the next tile of the queue until 200 tiles are accepted
    uv run golden-set export --version 0.4       # a dataset version with the accepted tiles as validation, the rest as train

`sample` writes `queue.jsonl` and `queue.json` to `--out` (default outputs/golden_set_drone); see `golden.sample` for the order.
Only projects whose imagery is sharper than the dataset's z19 tiles (drone, 2-13 cm/px) are in it, as the labels are
corrected on that imagery; the satellite projects (0.3-0.7 m/px) stay in train. `--all-imagery` takes every project.
The first n tiles of the queue are the set of size n, so asking for 200 later keeps the first 100.

`serve` opens the editor (create-golden-set, the React app; its build is served when it has one, else run `pnpm dev` there)
and serves it the tiles in queue order. Each submitted tile is written to `labels/<project>_<x>_<y>.geojson` (the corrected
labels in lon/lat, cut to the tile, and whether the tile was accepted or rejected as unusable) and logged to
`reviews.jsonl`. A rejected tile does not count: the queue goes on until n tiles are accepted. Restart it any time; it
carries on where it stopped.

Several people can review at once, each on their own: each editor pops the first tile of the queue that is neither
reviewed nor held by someone else, and holds it while it is open (the editor renews the hold every minute). A tile popped
and not submitted, because the tab was closed or the server restarted, goes back into the queue after CLAIM_TTL. Each
review records who made it (a name the editor asks for once). `--host 0.0.0.0` serves it beyond this machine.

`export` writes a dataset version: the accepted tiles with their corrected labels are the validation split, the rest of
the old train and validation splits is train, and test is unchanged.
"""

import argparse
import itertools
import json
import logging
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from werkzeug.serving import make_server

from golden import sample
from golden.tiles import TileSource, drone_projects, labels_path, parse_key
from pipeline.layout import open_dataset

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "golden_set_drone"  # the first set, from every project, is in outputs/golden_set
DIST = ROOT / "create-golden-set" / "dist"
DATASET = "hub:LundAISociety/hot-building-segmentation@v0.3"
STATUSES = ("accepted", "rejected")
PREFETCH = 2  # tiles prepared ahead of the one being reviewed
CLAIM_TTL = 10 * 60  # s a popped tile stays held without the editor renewing it, then it goes back into the queue


class Conflict(Exception):
    """The tile is held by someone else."""


class Session:
    """The queue, which of its tiles were reviewed, and the files the reviews go to."""

    def __init__(self, out: Path, n: int, source: TileSource):
        self.out, self.n, self.source = out, n, source
        self.items, self.meta = sample.read_queue(out)
        self.rank_of = {item["key"]: item["rank"] for item in self.items}
        self.lock = threading.Lock()
        self.status: dict[int, str] = {}
        for path in sorted((out / "labels").glob("*.geojson")):
            props = json.loads(path.read_text())["properties"]
            self.status[self.rank_of[props["key"]]] = props["status"]
        self.claims: dict[int, tuple[str, float]] = {}  # rank -> (reviewer, when the hold runs out); in memory: a restart frees them
        self.cache: dict[int, dict[str, Any]] = {}
        self.pending: dict[int, threading.Event] = {}  # being prefetched; set when done

    def saved(self, rank: int) -> dict[str, Any] | None:
        path = labels_path(self.out, parse_key(self.items[rank]["key"]))
        return json.loads(path.read_text()) if path.exists() else None

    def _holder(self, rank: int) -> str | None:
        """Who holds the tile now, None when nobody does (or the hold ran out)."""
        claim = self.claims.get(rank)
        return claim[0] if claim and claim[1] > time.time() else None

    def _free(self) -> Iterator[int]:
        """The tiles that are neither reviewed nor held, in queue order."""
        return (i for i in range(len(self.items)) if i not in self.status and self._holder(i) is None)

    def _done(self) -> bool:
        return sum(s == "accepted" for s in self.status.values()) >= self.n

    def next_rank(self) -> int | None:
        """The first tile of the queue nobody has reviewed or holds, None once n tiles are accepted (or the queue is used up)."""
        return None if self._done() else next(self._free(), None)

    def pop(self, reviewer: str) -> int | None:
        """The tile `reviewer` works on: the one they hold if they hold one, else the next free one, which they now hold."""
        with self.lock:
            mine = [r for r in self.claims if r not in self.status and self._holder(r) == reviewer]
            if mine:
                rank = min(mine)
            elif (rank := self.next_rank()) is None:
                return None
            self.claims[rank] = (reviewer, time.time() + CLAIM_TTL)
            return rank

    def hold(self, rank: int, reviewer: str) -> None:
        """Renew `reviewer`'s hold on a tile they have open; raises Conflict when someone else holds it."""
        with self.lock:
            holder = self._holder(rank)
            if holder not in (None, reviewer):
                raise Conflict(rank)
            if rank not in self.status:
                self.claims[rank] = (reviewer, time.time() + CLAIM_TTL)

    def state(self, reviewer: str = "") -> dict[str, Any]:
        with self.lock:
            nxt = self.next_rank()
            held = {r: h for r in self.claims if r not in self.status and (h := self._holder(r)) is not None}
            last = max([*self.status, *held, nxt if nxt is not None else -1])
            shown = [
                {"rank": i, "key": self.items[i]["key"], "stratum": self.items[i]["stratum"], "status": self.status.get(i), "held": None if i not in held else "you" if held[i] == reviewer else "other"}
                for i in range(last + 1)
                if i in self.status or i in held or i == nxt
            ]
            return {
                "n": self.n,
                "accepted": sum(s == "accepted" for s in self.status.values()),
                "rejected": sum(s == "rejected" for s in self.status.values()),
                "next": nxt,
                "ahead": [] if self._done() else list(itertools.islice(self._free(), PREFETCH)),  # the tiles popped next, which the editor loads ahead
                "dataset": self.meta["dataset"],
                "items": shown,
            }

    def tile(self, rank: int) -> dict[str, Any]:
        """The tile at `rank` for the editor; the next PREFETCH tiles not reviewed yet are prepared meanwhile, so they open at once."""
        if (ready := self.pending.get(rank)) is not None:
            ready.wait(timeout=120)
        payload = self.cache.pop(rank, None) or self._payload(rank)
        with self.lock:
            ahead = [i for i in itertools.islice(self._free(), PREFETCH + 1) if i != rank][:PREFETCH]
        ahead = [i for i in ahead if i not in self.cache and i not in self.pending]
        if ahead:
            self.pending.update({i: threading.Event() for i in ahead})
            threading.Thread(target=self._prefetch, args=(ahead,), daemon=True).start()
        return payload

    def _payload(self, rank: int) -> dict[str, Any]:
        item = self.items[rank]
        saved = self.saved(rank)
        payload = self.source.payload(parse_key(item["key"]), saved)
        return {**payload, "rank": rank, "stratum": item["stratum"], "status": self.status.get(rank), "note": (saved or {}).get("properties", {}).get("note", "")}

    def _prefetch(self, ranks: list[int]) -> None:
        for rank in ranks:  # in order, so the nearest is ready first
            try:
                self.cache[rank] = self._payload(rank)
            except Exception as e:  # noqa: BLE001  # the request for it will fail with the error itself
                print(f"prefetching tile {rank} failed: {e}", file=sys.stderr)
            finally:
                self.pending.pop(rank).set()

    def submit(self, rank: int, status: str, features: list[dict[str, Any]], note: str, reviewer: str = "", name: str = "") -> None:
        """Save the review of a tile; raises Conflict when someone else holds it."""
        if status not in STATUSES:
            raise ValueError(status)
        with self.lock:
            if self._holder(rank) not in (None, reviewer):
                raise Conflict(rank)
        key = parse_key(self.items[rank]["key"])
        geojson = {
            "type": "FeatureCollection",
            "properties": {
                "key": self.items[rank]["key"],
                "rank": rank,
                "stratum": self.items[rank]["stratum"],
                "status": status,
                "note": note,
                "reviewer": name or reviewer,
                "reviewed_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "dataset": self.meta["dataset"],
            },
            "features": self.source.to_geojson(key, features) if status == "accepted" else [],
        }
        path = labels_path(self.out, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            path.with_suffix(".tmp").write_text(json.dumps(geojson) + "\n")
            path.with_suffix(".tmp").replace(path)
            with (self.out / "reviews.jsonl").open("a") as f:
                f.write(json.dumps({**geojson["properties"], "labels": len(geojson["features"])}) + "\n")
            self.status[rank] = status
            self.claims.pop(rank, None)
            self.cache.pop(rank, None)


def make_app(session: Session) -> Flask:
    app = Flask(__name__)

    def reviewer() -> str:
        """The editor's id for the person using it (kept in their browser), so each person holds their own tile."""
        return request.headers.get("X-Reviewer", "")

    @app.errorhandler(Conflict)
    def conflict(e: Conflict) -> tuple[Response, int]:
        return jsonify({"error": f"tile #{e.args[0]} is held by someone else", "state": session.state(reviewer())}), 409

    @app.get("/api/state")
    def state() -> Response:
        return jsonify(session.state(reviewer()))

    @app.post("/api/pop")
    def pop() -> Response:
        """The tile this person works on: the one they hold, else the next free one of the queue."""
        rank = session.pop(reviewer())
        return jsonify({"rank": rank, "state": session.state(reviewer())})

    @app.post("/api/hold/<int:rank>")
    def hold(rank: int) -> Response:
        """Keep the tile this person has open from going back into the queue."""
        session.hold(rank, reviewer())
        return jsonify({"ok": True})

    @app.get("/api/tile/<int:rank>")
    def tile(rank: int) -> Response:
        if not 0 <= rank < len(session.items):
            abort(404)
        return jsonify(session.tile(rank))

    @app.get("/api/image/<int:project>/<int:x>/<int:y>")
    def image(project: int, x: int, y: int) -> Response:
        body = session.source.image((project, x, y))
        if body is None:
            abort(404)
        mimetype = "image/png" if body.startswith(b"\x89PNG") else "image/jpeg"
        return Response(body, mimetype=mimetype, headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/probability/<int:project>/<int:x>/<int:y>")
    def probability(project: int, x: int, y: int) -> Response:
        return Response(session.source.probability_png((project, x, y)), mimetype="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/shift")
    def shift() -> Response:
        p = request.get_json()
        return jsonify(session.source.tile_shift(parse_key(p["key"]), p["features"]))

    @app.post("/api/fit")
    def fit() -> Response:
        p = request.get_json()
        return jsonify(session.source.fit(parse_key(p["key"]), p["feature"]))

    @app.post("/api/submit")
    def submit() -> Response:
        p = request.get_json()
        session.submit(int(p["rank"]), p["status"], p.get("features", []), p.get("note", ""), reviewer(), p.get("name", ""))
        rank = session.pop(reviewer())
        return jsonify({"rank": rank, "state": session.state(reviewer())})

    @app.get("/")
    @app.get("/<path:path>")
    def static_files(path: str = "index.html") -> Response:
        if not (DIST / "index.html").exists():
            return Response("the editor is not built: run `pnpm install && pnpm build` in create-golden-set, or `pnpm dev` there\n", mimetype="text/plain")
        return send_from_directory(DIST, path if (DIST / path).is_file() else "index.html", max_age=0)

    return app


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def cmd_sample(args: argparse.Namespace) -> None:
    if (args.out / "queue.jsonl").exists() and not args.force:
        sys.exit(f"{args.out / 'queue.jsonl'} exists: the queue must not change under a set being reviewed (--force to rewrite it)")
    print(f"describing the tiles of {args.dataset} by the buildings of {args.predictions}…", file=sys.stderr)
    ds = open_dataset(args.dataset)
    tiles = sample.tile_features(ds, args.predictions)
    drone: dict[int, float | None] = {}
    if not args.all_imagery:  # the set is corrected on drone imagery; the satellite projects stay in train
        drone = drone_projects(ds)
        tiles = [t for t in tiles if drone[t.project_id] is not None]
        print(f"{sum(v is not None for v in drone.values())} of {len(drone)} projects have drone imagery: {len(tiles)} tiles", file=sys.stderr)
    order, strata, th = sample.queue(tiles, args.seed, args.project_power, args.stratum_power)
    meta = {
        "dataset": args.dataset,
        "predictions": args.predictions,
        "seed": args.seed,
        "project_power": args.project_power,
        "stratum_power": args.stratum_power,
        "drone_only": not args.all_imagery,
        "drone_projects": {str(p): v for p, v in sorted(drone.items()) if v is not None},
        "thresholds": th.__dict__,
        "tiles": len(order),
        "made_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    sample.write_queue(args.out, tiles, order, strata, meta)
    print(f"wrote the queue of {len(order)} tiles to {args.out / 'queue.jsonl'}")


def cmd_serve(args: argparse.Namespace) -> None:
    _, meta = sample.read_queue(args.out)
    print(f"opening {meta['dataset']}…", file=sys.stderr)
    session = Session(args.out, args.n, TileSource(open_dataset(meta["dataset"]), meta["predictions"]))
    app = make_app(session)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    server = make_server(args.host, args.port if port_free(args.port) else 0, app, threaded=True)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{server.server_port}"
    s = session.state()
    print(f"golden set: {s['accepted']}/{args.n} accepted, {s['rejected']} rejected; reviews go to {args.out / 'labels'}", file=sys.stderr)
    if (DIST / "index.html").exists():
        print(f"editor at {url}", file=sys.stderr)
        if not args.no_browser:
            webbrowser.open(url)
    else:
        print(f"API at {url}; start the editor with `pnpm dev` in create-golden-set (it proxies /api to port {server.server_port})", file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def cmd_export(args: argparse.Namespace) -> None:
    from golden.export import export

    manifest = export(args.out, args.to or ROOT / "outputs" / f"v{args.version}", args.version, args.base)
    print(f"wrote version {manifest['dataset']['version']} ({manifest['dataset']['tiles']} tiles) to {args.to or ROOT / 'outputs' / f'v{args.version}'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT, help="folder of the queue and the reviews (default outputs/golden_set_drone)")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("sample", help="write the queue")
    p.add_argument("--dataset", default=DATASET, help="dataset version: a folder or hub:<repo>@<revision>")
    p.add_argument("--predictions", default=sample.PREDICTION_SET, help="the prediction set that describes the tiles")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project-power", type=float, default=sample.PROJECT_POWER, help="projects weigh tiles ** this (1: in proportion)")
    p.add_argument("--stratum-power", type=float, default=sample.STRATUM_POWER, help="strata weigh tiles ** this within a project")
    p.add_argument("--force", action="store_true", help="rewrite an existing queue")
    p.add_argument("--all-imagery", action="store_true", help="also the projects with no imagery sharper than the dataset's (satellite)")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("serve", help="open the editor")
    p.add_argument("--n", type=int, required=True, help="tiles to accept into the set")
    p.add_argument("--host", default="127.0.0.1", help="address to listen on: 0.0.0.0 lets other machines in")
    p.add_argument("--port", type=int, default=8788)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("export", help="write the dataset version with the golden set as validation")
    p.add_argument("--version", type=float, required=True, help="the version number of the result, e.g. 0.4")
    p.add_argument("--to", type=Path, help="output folder (default outputs/v<version>)")
    p.add_argument("--base", help="the version the tiles come from (default: the queue's); it must have the same tiles and images, as v0.0 has for v0.3")
    p.set_defaults(func=cmd_export)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
