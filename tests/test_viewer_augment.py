import cv2
import numpy as np
import torch
from hot_worker.augment import Augment
from hot_worker.config import Config
from hot_worker.data import SHARP, load_windowed
from hot_worker.windows import Window
from worker_data import SIZE, TILE, solid, write_split, write_tiles

from viewer.augment import card, colour_and_noise, encode_targets, make_app, pick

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
    with_sharp = card(tiles, 1, windows=3, rng=np.random.default_rng(0), augment=AUGMENT)
    assert [v.caption.split(":")[0] for v in with_sharp.views] == [
        "the tile, as stored",
        "the tile, from the sharper imagery",
        "window",
        "window",
        "window",
    ]
    assert with_sharp.key == f"1/{TILE[0] + 1}/{TILE[1]}" and "loss weights" in with_sharp.title
    assert all(v.image[:2] == b"\xff\xd8" and v.targets[:4] == b"\x89PNG" for v in with_sharp.views)
    without = card(tiles, 5, windows=1, rng=np.random.default_rng(0), augment=AUGMENT)  # a tile the context does not have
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
    app = make_app([card(tiles, 0, 2, np.random.default_rng(0), AUGMENT)], "a title").test_client()
    data = app.get("/api/cards").get_json()
    assert data["title"] == "a title" and len(data["cards"][0]["views"]) == 4
    assert app.get("/api/image/0/3").mimetype == "image/jpeg" and app.get("/api/targets/0/3").mimetype == "image/png"
    assert app.get("/").status_code == 200


def test_a_window_has_an_image_after_the_colour_and_noise_and_the_tile_does_not(tmp_path):
    views = card(tiles_with_context(tmp_path), 1, windows=4, rng=np.random.default_rng(0), augment=AUGMENT).views
    assert views[0].coloured is None and views[1].coloured is None
    assert all(v.coloured is not None and v.coloured[:2] == b"\xff\xd8" and "colour/noise" in v.caption for v in views[2:])
    app = make_app([card(tiles_with_context(tmp_path), 0, 1, np.random.default_rng(0), AUGMENT)], "t").test_client()
    assert app.get("/api/cards").get_json()["cards"][0]["views"][-1]["coloured"] is True
    assert app.get("/api/coloured/0/2").mimetype == "image/jpeg"


def test_the_colour_step_says_when_it_changed_nothing():
    image = np.full((16, 16, 3), 120, np.uint8)
    torch.manual_seed(0)
    verdicts = {colour_and_noise(image, AUGMENT)[1] for _ in range(60)}
    assert verdicts == {True, False}  # 30% and 20% of the samples are touched, most are not
