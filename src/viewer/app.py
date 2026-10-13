"""Ask a human which of two dataset versions labels a set of tiles better, e.g. before and after a cleaning step.

    uv run viewer A B                        # the 30 tiles where A and B differ most
    uv run viewer A B --tiles keys.txt       # these tiles; one `<project_id>/<tile_x>/<tile_y>` per line, then an optional note
    uv run viewer v0.0 outputs/align_shift_local --question "Do the shifted buildings sit better on the imagery?"

A and B are version folders (`outputs/<run>`), dataset tags (`v0.0`) or `hub:<repo>@<revision>`. The page opens in the
browser and shows each tile with its two labellings side by side in random order, so the reviewer does not know which
is A. When they press Finish the process exits and prints the result; it is also written as JSON after every answer
(default `outputs/reviews/<time>.json`), so an interrupted review keeps what was answered.
"""

import argparse
import json
import logging
import random
import signal
import socket
import sys
import threading
import webbrowser
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request, send_file
from werkzeug.serving import make_server

from inference.model import SIZE
from viewer import data

INDEX_HTML = Path(__file__).with_name("index.html")
REVIEWS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "reviews"
CHOICES = ("a", "b", "tie")


def read_tiles(path: str) -> list[tuple[str, str]]:
    """(key, note) per line of `path` (`-` for stdin); blank lines and `#` comments are skipped."""
    text = sys.stdin.read() if path == "-" else Path(path).read_text()
    out = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            key, _, note = line.partition(" ")
            data.parse_key(key)  # fails on a malformed key
            out.append((key, note.strip()))
    return out


class Review:
    """The tiles under review, the answers so far, and the JSON file they are written to."""

    def __init__(self, a: str, b: str, question: str, tiles: list[dict[str, Any]], out: Path):
        self.a, self.b, self.question, self.tiles, self.out = a, b, question, tiles, out
        self.started = datetime.now(UTC).isoformat(timespec="seconds")
        self.finished: str | None = None
        self.lock = threading.Lock()
        self.done = threading.Event()

    def answer(self, i: int, choice: str | None, comment: str) -> None:
        if choice is not None and choice not in CHOICES:
            raise ValueError(choice)
        with self.lock:
            self.tiles[i].update(choice=choice, comment=comment)
            self.save()

    def summary(self) -> dict[str, int]:
        counts = {c: sum(t["choice"] == c for t in self.tiles) for c in CHOICES}
        return {**counts, "unanswered": sum(t["choice"] is None for t in self.tiles)}

    def result(self) -> dict[str, Any]:
        tiles = [{k: v for k, v in t.items() if k not in ("paths_a", "paths_b")} for t in self.tiles]
        return {"a": self.a, "b": self.b, "question": self.question, "started": self.started, "finished": self.finished,
                "summary": self.summary(), "tiles": tiles}

    def save(self) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.result(), indent=1) + "\n")
        tmp.replace(self.out)

    def page(self) -> dict[str, Any]:
        """What the page gets: the two labellings of each tile as left and right, never which one is A."""
        tiles = []
        for t in self.tiles:
            left, right = ("a", "b") if t["a_side"] == "left" else ("b", "a")
            choice = {left: "left", right: "right"}.get(t["choice"], t["choice"])
            tiles.append({"key": t["key"], "note": t["note"], "choice": choice, "comment": t["comment"],
                          "left": {"in": t[f"in_{left}"], "paths": t[f"paths_{left}"]},
                          "right": {"in": t[f"in_{right}"], "paths": t[f"paths_{right}"]}})
        return {"question": self.question, "size": SIZE, "tiles": tiles}

    def to_choice(self, i: int, shown: str | None) -> str | None:
        """`left` / `right` as shown on the page to `a` / `b`."""
        if shown not in ("left", "right"):
            return shown
        return "a" if shown == self.tiles[i]["a_side"] else "b"


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0  # werkzeug exits rather than raises when the port is taken


def make_app(review: Review, images: dict[str, bytes]) -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index() -> Response:
        return send_file(INDEX_HTML, max_age=0)

    @app.get("/api/review")
    def get_review() -> Response:
        return jsonify(review.page())

    @app.get("/api/image/<int:i>")
    def image(i: int) -> Response:
        body = images[review.tiles[i]["key"]]
        mimetype = "image/png" if body.startswith(b"\x89PNG") else "image/jpeg"
        # cached, so the page asks for /api/image/<i>?key=<tile key>: another review's tile i is another URL
        return Response(body, mimetype=mimetype, headers={"Cache-Control": "max-age=86400"})

    @app.post("/api/answer")
    def answer() -> Response:
        p = request.get_json()
        review.answer(p["i"], review.to_choice(p["i"], p["choice"]), p.get("comment", ""))
        return jsonify(ok=True)

    @app.post("/api/finish")
    def finish() -> Response:
        review.done.set()
        return jsonify(ok=True)

    return app


def report(review: Review) -> str:
    """What the process prints at the end, for whoever started the review."""
    s = review.summary()
    lines = [f"review written to {review.out}",
             f"A better: {s['a']} · B better: {s['b']} · tie / can't tell: {s['tie']} · unanswered: {s['unanswered']}"
             + ("" if review.finished else " (not finished)")]
    for t in review.tiles:
        if t["choice"] or t["comment"]:
            lines.append(f"  {t['key']}: {t['choice'] or '-'}" + (f"  \"{t['comment']}\"" if t["comment"] else ""))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", help="the version before the change")
    parser.add_argument("b", help="the version after the change")
    parser.add_argument("--tiles", help="file of tiles to review (`-` for stdin): `<project_id>/<tile_x>/<tile_y> [note]` per line")
    parser.add_argument("--top", type=int, default=30, help="without --tiles, review this many of the most different tiles")
    parser.add_argument("--shared", action="store_true", help="without --tiles, only review tiles that both versions have (not the ones a step dropped)")
    parser.add_argument("--question", default="Which labels are better?", help="shown at the top of the page")
    parser.add_argument("--out", type=Path, help="the result JSON (default outputs/reviews/<time>.json)")
    parser.add_argument("--port", type=int, default=8787, help="falls back to a free port when taken")
    parser.add_argument("--no-browser", action="store_true", help="only print the URL")
    args = parser.parse_args()

    print("loading labels…", file=sys.stderr)
    la, lb = data.load_labels(data.open_source(args.a)), data.load_labels(data.open_source(args.b))
    if args.tiles:
        picks = read_tiles(args.tiles)
        if unknown := [k for k, _ in picks if k not in la.rows and k not in lb.rows]:
            sys.exit(f"tiles in neither version: {', '.join(unknown)}")
        diffs = [data.diff_tile(la, lb, k) for k, _ in picks]
        notes = [n for _, n in picks]
    else:
        diffs = data.most_different(la, lb, args.shared)[: args.top]
        notes = [""] * len(diffs)
    if not diffs:
        print("A and B label every tile the same: nothing to review")
        return

    tiles = [{"key": d.key, "note": note, "a_side": random.choice(["left", "right"]),
              "in_a": d.in_a, "in_b": d.in_b, "n_a": d.n_a, "n_b": d.n_b, "iou": d.iou, "choice": None, "comment": "",
              "paths_a": data.svg_paths(la.geoms.get(d.key, []), d.key), "paths_b": data.svg_paths(lb.geoms.get(d.key, []), d.key)}
             for d, note in zip(diffs, notes, strict=True)]
    out = args.out or REVIEWS_DIR / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"
    review = Review(args.a, args.b, args.question, tiles, out)
    review.save()
    print(f"loading {len(tiles)} images…", file=sys.stderr)
    app = make_app(review, data.images(la, lb, [t["key"] for t in tiles]))

    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # no line per request
    server = make_server("127.0.0.1", args.port if port_free(args.port) else 0, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"review {len(tiles)} tiles at {url} (answers go to {out})", file=sys.stderr)
    if not args.no_browser:
        webbrowser.open(url)
    signal.signal(signal.SIGTERM, signal.default_int_handler)  # a killed review still saves and reports
    try:
        review.done.wait()
        review.finished = datetime.now(UTC).isoformat(timespec="seconds")
    except KeyboardInterrupt:
        pass
    server.shutdown()
    with review.lock:
        review.save()
    print(report(review))


if __name__ == "__main__":
    main()
