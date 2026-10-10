"""Web viewer: compare the labels of two dataset sources tile by tile and record which one is better.

    uv run viewer                 # http://127.0.0.1:8787
    uv run viewer --port 8000

Sources are HF revisions of the dataset or local `outputs/<run>` directories (see `viewer.data`).
Preferences are appended to `outputs/preferences.jsonl`.
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_file

from inference.model import DATASET_REVISION
from viewer import data

app = Flask(__name__)
INDEX_HTML = Path(__file__).with_name("index.html")


def _args() -> tuple[str, str, str]:
    return request.args["a"], request.args["b"], request.args.get("split", "train")


@app.get("/")
def index() -> Response:
    return send_file(INDEX_HTML, max_age=0)  # always revalidate, so a restart serves the edited page


@app.get("/api/sources")
def sources() -> Response:
    return jsonify(
        revisions=data.list_revisions(), local=data.list_local(), splits=data.SPLITS, pinned=DATASET_REVISION
    )


@app.get("/api/compare")
def compare() -> Response | tuple[Response, int]:
    a, b, split = _args()
    try:
        tiles = data.compare(a, b, split)
    except Exception as e:  # bad revision, missing split, ...
        return jsonify(error=f"{type(e).__name__}: {e}"), 400
    prefs = data.load_prefs(a, b, split)
    return jsonify(tiles=tiles, prefs=prefs)


@app.get("/api/shapes")
def shapes() -> Response:
    a, b, split = _args()
    return jsonify(data.tile_shapes(a, b, split, request.args["key"]))


@app.get("/api/image")
def image() -> Response:
    a, b, split = _args()
    body = data.image_bytes(a, b, split, request.args["key"])
    mimetype = "image/png" if body.startswith(b"\x89PNG") else "image/jpeg"
    return Response(body, mimetype=mimetype, headers={"Cache-Control": "max-age=86400"})


@app.post("/api/pref")
def pref() -> Response:
    p = request.get_json()
    data.save_pref(p["a"], p["b"], p["split"], p["key"], p["index"], p["choice"], datetime.now(UTC).isoformat())
    return jsonify(ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
