from pathlib import Path

import cv2
import numpy as np
import torch
from hot_worker.augment import Augment
from hot_worker.config import Config
from hot_worker.data import SHARP, load_windowed
from hot_worker.windows import Window
from worker_data import SIZE, TILE, solid, write_split, write_tiles

from viewer.augment import card, colour_windows, encode_targets, make_app, pick

AUGMENT = Augment(torch.device("cpu"), compiled=False)


def tiles_with_context(tmp_path):
    write_split(tmp_path / "data", "train", tiles=6)
    write_tiles(tmp_path / "context", "train", [(1, TILE[0] + i, TILE[1], solid((0, 200, 0), SHARP), []) for i in range(3)])
    cfg = Config(
        dataset=str(tmp_path / "data"), work=tmp_path / "work", img_size=SIZE, procs=1, device="cpu", context=str(tmp_path / "context")
    )
    return load_windowed(cfg, "train")


def test_a_card_has_the_stored_tile_the_sharp_one_and_the_windows(tmp_path):
    tiles = tiles_with_context(tmp_path)
    with_sharp = card(tiles, 1, windows=3, rng=np.random.default_rng(0))
    assert [v.caption.split(":")[0] for v in with_sharp.views] == [
        "the tile, as stored",
        "the tile, from the sharper imagery",
        "window",
        "window",
        "window",
    ]
    assert with_sharp.key == f"1/{TILE[0] + 1}/{TILE[1]}" and "loss weight" in with_sharp.title
    assert all(v.image[:2] == b"\xff\xd8" and v.targets[:4] == b"\x89PNG" for v in with_sharp.views)
    without = card(tiles, 5, windows=1, rng=np.random.default_rng(0))  # a tile the context does not have
    assert len(without.views) == 2


def test_the_targets_are_drawn_over_the_image_and_what_is_not_seen_is_dimmed(tmp_path):
    x, y = TILE
    window = Window(x + 6.0, y + 0.5, 1.0)  # half over the last tile (the sixth), half beyond it
    sample = tiles_with_context(tmp_path).render(1, window, False)
    overlay = cv2.imdecode(np.frombuffer(encode_targets(sample), np.uint8), cv2.IMREAD_UNCHANGED)
    assert overlay is not None and overlay.shape == (SIZE, SIZE, 4)
    unseen = overlay[:, SIZE // 2 + 2 :]
    assert (unseen[..., 3] == 255).all() and (unseen[..., :3] == 0).all()  # opaque black where nothing is seen
    assert overlay[:, : SIZE // 2 - 2, 3].min() == 0  # and clear where the tile has no target


def test_the_picks_are_tiles_with_buildings_and_half_of_them_have_a_sharp_image(tmp_path):
    tiles = tiles_with_context(tmp_path)
    picked = pick(tiles, 4, np.random.default_rng(0), min_buildings=2)
    assert len(picked) == len(set(picked)) == 4
    assert sum(tiles.keys[i] in tiles.context.rows for i in picked) == 2  # type: ignore[union-attr]


def test_the_page_serves_the_cards_and_their_images(tmp_path):
    tiles = tiles_with_context(tmp_path)
    app = make_app([card(tiles, 0, 2, np.random.default_rng(0))], "a title").test_client()
    data = app.get("/api/cards").get_json()
    assert data["title"] == "a title" and len(data["cards"][0]["views"]) == 4
    assert app.get("/api/image/0/3").mimetype == "image/jpeg" and app.get("/api/targets/0/3").mimetype == "image/png"
    assert app.get("/").status_code == 200


def test_the_windows_are_coloured_as_a_batch_and_the_caption_says_how(tmp_path):
    class Always(Augment):
        STYLE_SHARE, LOOK_SHARE = 1.0, 1.0

    tiles = tiles_with_context(tmp_path)
    rng = np.random.default_rng(0)
    cards = [card(tiles, i, windows=2, rng=rng) for i in (0, 1, 2)]
    assert all(v.coloured is None and (v.raw is not None) == v.caption.startswith("window") for c in cards for v in c.views)
    colour_windows(cards, Always(torch.device("cpu"), compiled=False))
    windows = [v for c in cards for v in c.views if v.caption.startswith("window")]
    assert len(windows) == 6 and all(v.raw is None and v.coloured is not None and v.coloured[:2] == b"\xff\xd8" for v in windows)
    assert all("colour: colours of 1/" in v.caption for v in windows)  # the style is that of a window of one of the tiles
    assert all(v.coloured is None for c in cards for v in c.views if not v.caption.startswith("window"))
    app = make_app(cards[:1], "t").test_client()
    assert app.get("/api/cards").get_json()["cards"][0]["views"][-1]["coloured"] is True
    assert app.get("/api/coloured/0/2").mimetype == "image/jpeg"


def test_a_window_that_the_colour_step_left_alone_says_so(tmp_path):
    augment = Augment(torch.device("cpu"), compiled=False)
    augment.STYLE_SHARE = augment.LOOK_SHARE = 0.0
    cards = [card(tiles_with_context(tmp_path), 0, windows=3, rng=np.random.default_rng(0))]
    torch.manual_seed(1)
    colour_windows(cards, augment)
    captions = [v.caption for v in cards[0].views if v.caption.startswith("window")]
    assert all(c.endswith(("colour: none", "colour: jitter and noise")) for c in captions)


def test_every_run_has_its_own_image_urls_so_the_browser_cannot_show_another_runs_pictures(tmp_path):
    tiles = tiles_with_context(tmp_path)
    cards = [card(tiles, 0, 1, np.random.default_rng(0))]
    first, second = (make_app(cards, "t").test_client().get("/api/cards").get_json()["run"] for _ in range(2))
    assert first != second and len(first) == 8
    html = (Path(__file__).parents[1] / "src" / "viewer" / "augment.html").read_text()
    assert all(f"/api/{kind}/${{i}}/${{j}}?run=${{r.run}}" in html for kind in ("image", "coloured", "targets"))
