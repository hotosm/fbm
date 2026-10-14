"""Look at what the model is trained on: each tile as it is stored, from the sharper imagery where there is some, and as
several random training windows (shifted, zoomed, turned, mirrored, with the colour changes of the GPU), with the targets drawn over
every image.

    uv run viewer-augment outputs/v0.2-no-mexico-hurricane --context outputs/context            # 12 tiles, 6 windows each
    uv run viewer-augment outputs/v0.2-no-mexico-hurricane --tiles keys.txt --windows 8 --seed 3

The tiles are those of the train split. Without --tiles, `--n` tiles with buildings are picked at random, half of them from
projects that have sharper imagery when there is a context. A window is drawn as in training (`--shift`, `--max-angle` and the
other flags of the training run), so the page shows what a batch holds. Green is the interior target, red the border, black
what the window does not see (the loss ignores it). Hold `h` to hide the targets, `c` to see a window before its colour
changes. A caption says whose colours it was given, which look it was graded with, or that nothing was done.
"""

import argparse
import logging
import socket
import threading
import uuid
import webbrowser
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from flask import Flask, Response, jsonify, send_file
from werkzeug.serving import make_server

from training.hot_worker.augment import Augment
from training.hot_worker.colour import load_cubes
from training.hot_worker.config import Config
from training.hot_worker.data import Sample, WindowedTiles, load_windowed
from training.hot_worker.windows import Window, tile_window
from viewer import data

PAGE = Path(__file__).with_name("augment.html")


@dataclass
class View:
    caption: str
    image: bytes  # JPEG: what the window shows, before the colour changes of the GPU
    targets: bytes  # PNG with alpha, drawn over the image
    coloured: bytes | None = None  # JPEG: the same after them, which is what the model gets; None for the tile itself
    raw: np.ndarray | None = None  # the window's image until it has been coloured


@dataclass
class Card:
    key: str
    title: str
    views: list[View]


def encode_image(image: np.ndarray) -> bytes:
    return cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


def encode_targets(sample: Sample) -> bytes:
    """The targets as a picture with transparency: interior green, border red, what is not seen black."""
    interior, border = (sample.targets[k].astype(np.float32) / 255 for k in (0, 1))
    seen = sample.valid.astype(bool)
    rgba = np.zeros((*interior.shape, 4), np.float32)  # BGRA
    rgba[..., 1], rgba[..., 3] = 200, 0.4 * interior
    red = border > 0.05
    rgba[red] = (0, 0, 255, 0)
    rgba[red, 3] = border[red]
    rgba[~seen] = (0, 0, 0, 1.0)
    rgba[..., 3] *= 255
    return cv2.imencode(".png", rgba.astype(np.uint8))[1].tobytes()


def describe(window: Window, sharp: bool) -> str:
    """How a window differs from its tile."""
    return (
        f"side {window.side:.2f} · turned {np.degrees(window.angle):+.0f}°"
        + (" · mirrored" if window.mirror else "")
        + (" · sharp" if sharp else "")
    )


def view(caption: str, sample: Sample, window: bool = False) -> View:
    """A view of a sample. For a window, its image is kept until `colour_windows` has given it the colours of training."""
    return View(caption, encode_image(sample.image), encode_targets(sample), raw=sample.image if window else None)


def card(tiles: WindowedTiles, i: int, windows: int, rng: np.random.Generator) -> Card:
    """The views of tile i: stored, sharp (if it has one) and `windows` random windows."""
    project, x, y = tiles.keys[i]
    own = tile_window((x, y))
    views = [view("the tile, as stored", tiles.render(project, own, sharp=False))]
    if tiles.context is not None and (project, x, y) in tiles.context.rows:
        views.append(view("the tile, from the sharper imagery", tiles.render(project, own, sharp=True)))
    for _ in range(windows):
        _, window, sharp = tiles.draw(i, rng)
        sample = tiles.render(project, window, sharp)
        dx, dy = window.cx - (x + 0.5), window.cy - (y + 0.5)
        views.append(view(f"window: moved {dx:+.2f}, {dy:+.2f} · {describe(window, sample.sharp)}", sample, window=True))
    weights = tiles.weights.get(project, (1.0, 1.0, 1.0))
    return Card(f"{project}/{x}/{y}", f"loss weight {weights[0]:.2f}", views)


def colour_windows(cards: list[Card], augment: Augment) -> None:
    """Give the windows the colours of training and say what was done. They go through `augment` as one batch, as in
    training, so the colour and light that a window may take are those of the windows of other tiles."""
    windows = [(c, v) for c in cards for v in c.views if v.raw is not None]
    if not windows:
        return
    x = torch.from_numpy(np.stack([v.raw for _, v in windows])).permute(0, 3, 1, 2).float() / 255  # type: ignore[arg-type]
    coloured, notes = augment.apply(x, explain=True)
    for (_, v), after, before, note in zip(windows, coloured, x, notes, strict=True):
        parts = []
        if note.style_from is not None:
            parts.append(f"colours of {windows[note.style_from][0].key} {note.style_amount:.0%}")
        if note.look is not None:
            parts.append(f"{note.look} {note.look_strength:.0%}")
        if not parts:
            parts.append("jitter and noise" if bool((after - before).abs().max() > 2 / 255) else "none")
        v.caption += " · colour: " + ", ".join(parts)
        v.coloured = encode_image((after.clamp(0, 1).permute(1, 2, 0) * 255).round().to(torch.uint8).numpy())
        v.raw = None


def pick(tiles: WindowedTiles, n: int, rng: np.random.Generator, min_buildings: int = 6) -> list[int]:
    """n random tiles with at least `min_buildings` buildings, half of them from tiles that have a sharp image when there is a context."""
    counts = tiles.ds.select_columns(["labels"])["labels"]
    busy = [i for i in range(len(tiles)) if len(counts[int(tiles.indices[i])]) >= min_buildings]
    sharp = [i for i in busy if tiles.context is not None and tiles.keys[i] in tiles.context.rows]
    sharp_set = set(sharp)
    plain = [i for i in busy if i not in sharp_set]
    chosen = list(rng.choice(sharp, min(len(sharp), n // 2), replace=False)) if sharp else []
    chosen += list(rng.choice(plain, n - len(chosen), replace=False))
    return [int(i) for i in chosen]


def make_app(cards: list[Card], title: str) -> Flask:
    app = Flask(__name__)
    run = uuid.uuid4().hex[:8]  # in the URL of every image: the browser keeps images, and card 3 of another run is another picture

    @app.get("/")
    def index() -> Response:
        return send_file(PAGE, max_age=0)

    @app.get("/api/cards")
    def cards_json() -> Response:
        return jsonify(
            run=run,
            title=title,
            cards=[
                {"key": c.key, "title": c.title, "views": [{"caption": v.caption, "coloured": v.coloured is not None} for v in c.views]}
                for c in cards
            ],
        )

    @app.get("/api/image/<int:i>/<int:j>")
    def image(i: int, j: int) -> Response:
        return Response(cards[i].views[j].image, mimetype="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/coloured/<int:i>/<int:j>")
    def coloured(i: int, j: int) -> Response:
        return Response(cards[i].views[j].coloured, mimetype="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/targets/<int:i>/<int:j>")
    def targets(i: int, j: int) -> Response:
        return Response(cards[i].views[j].targets, mimetype="image/png", headers={"Cache-Control": "max-age=3600"})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="a dataset version folder in the pipeline.layout format")
    parser.add_argument("--context", help="folder of sharper images (build-context)")
    parser.add_argument("--project-weights", type=Path, default=Path("src/training/project_weights.json"))
    parser.add_argument("--tiles", help="file of tiles, `<project_id>/<tile_x>/<tile_y>` per line (default: random)")
    parser.add_argument("--n", type=int, default=12, help="tiles to pick without --tiles")
    parser.add_argument("--windows", type=int, default=6, help="random windows per tile")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--luts", type=Path, help="folder of .cube colour gradings to use besides the built-in looks")
    for name, default in (
        ("shift", 0.25),
        ("min-side", 0.84),
        ("max-side", 1.5),
        ("max-angle", 180.0),
        ("mirror", 0.5),
        ("sharp-share", 0.5),
    ):
        parser.add_argument(f"--{name}", type=float, default=default)
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)

    cfg = Config(
        dataset=args.dataset, work=Path("outputs/viewer-cache"), img_size=512, procs=1, device="cpu", context=args.context,
        project_weights=args.project_weights if args.project_weights.exists() else None, shift=args.shift, min_side=args.min_side,
        max_side=args.max_side, max_angle=args.max_angle, mirror=args.mirror, sharp_share=args.sharp_share,
    )  # fmt: skip
    tiles = load_windowed(cfg, "train")
    rng = np.random.default_rng(args.seed)
    if args.tiles:
        wanted = {
            data.parse_key(line.split("#")[0].split()[0])
            for line in Path(args.tiles).read_text().splitlines()
            if line.split("#")[0].strip()
        }
        picks = [i for i, key in enumerate(tiles.keys) if key in wanted]
    else:
        picks = pick(tiles, args.n, rng)
    print(f"rendering {len(picks)} tiles, {args.windows} windows each…", flush=True)
    cubes = load_cubes(args.luts) if args.luts else None
    augment = Augment(torch.device("cpu"), compiled=False, cubes=cubes)
    cards = [card(tiles, i, args.windows, rng) for i in picks]
    colour_windows(cards, augment)

    app = make_app(
        cards,
        f"{args.dataset} · shift {args.shift} · side {args.min_side}–{args.max_side} · up to {args.max_angle}° · mirrored {args.mirror:.0%} · seed {args.seed}",
    )
    with socket.socket() as s:
        free = s.connect_ex(("127.0.0.1", args.port)) != 0
    server = make_server("127.0.0.1", args.port if free else 0, app, threaded=True)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"{len(cards)} tiles at {url}  (^C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
