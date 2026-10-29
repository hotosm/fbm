from collections.abc import Callable
from pathlib import Path

import pytest
import torch
from hot_worker.augment import Augment
from hot_worker.colour import (
    LOOKS,
    LUT_SIZE,
    MAX_RATIO,
    Look,
    apply_luts,
    fill_black,
    fourier_style,
    grade,
    identity_grid,
    load_cubes,
    lut_of,
    read_cube,
)


def picture(color: tuple[float, float, float], size: int = 32, seed: int = 0) -> torch.Tensor:
    """(1, 3, size, size): a colour with some texture, in [0, 1]."""
    texture = torch.rand(1, 1, size, size, generator=torch.Generator().manual_seed(seed)) * 0.1
    return (torch.tensor(color).view(1, 3, 1, 1) + texture).clamp(0, 1)


def test_a_style_swap_gives_the_colour_of_the_other_image_and_keeps_the_structure() -> None:
    x, reference = picture((0.45, 0.5, 0.4)), picture((0.55, 0.45, 0.45), seed=1)  # within MAX_RATIO of each other
    out = fourier_style(x, reference, beta=0.1, amount=torch.ones(1))
    assert torch.allclose(out.mean((2, 3)), reference.mean((2, 3)), atol=0.02)  # the average colour is the other image's
    assert not torch.allclose(out.mean((2, 3)), x.mean((2, 3)), atol=0.04)
    # the edges stay: the image's own high frequencies are what is left once the colour is taken away

    def detail(t: torch.Tensor) -> torch.Tensor:
        return t - t.mean((2, 3), keepdim=True)

    assert torch.corrcoef(torch.stack([detail(out).flatten(), detail(x).flatten()]))[0, 1] > 0.9


def test_a_style_swap_cannot_change_an_image_by_more_than_the_cap() -> None:
    x = picture((0.2, 0.3, 0.25))
    for reference in (picture((0.9, 0.9, 0.9), seed=1), picture((0.01, 0.01, 0.01), seed=2)):  # far brighter, far darker
        out = fourier_style(x, reference, beta=0.1, amount=torch.ones(1))
        ratio = out.mean((2, 3)) / x.mean((2, 3))
        assert ((ratio < MAX_RATIO + 0.03) & (ratio > 1 / MAX_RATIO - 0.03)).all(), ratio


def test_a_style_swap_of_amount_zero_or_with_itself_changes_nothing() -> None:
    x, reference = picture((0.2, 0.6, 0.2)), picture((0.8, 0.5, 0.2), seed=1)
    assert torch.allclose(fourier_style(x, reference, 0.1, torch.zeros(1)), x, atol=1e-5)
    assert torch.allclose(fourier_style(x, x, 0.1, torch.ones(1)), x, atol=1e-5)


def test_half_the_amount_is_half_way_between_the_colours() -> None:
    x, reference = picture((0.5, 0.5, 0.4)), picture((0.6, 0.45, 0.45), seed=1)
    half = fourier_style(x, reference, 0.1, torch.full((1,), 0.5)).mean((2, 3))
    assert torch.allclose(half, (x.mean((2, 3)) + reference.mean((2, 3))) / 2, atol=0.02)


def test_black_pixels_are_filled_with_the_colour_of_the_rest_before_the_spectrum_is_taken() -> None:
    x = picture((0.6, 0.4, 0.2))
    x[:, :, :, 16:] = 0  # half of it has no imagery
    black = x.amax(1, keepdim=True) <= 2 / 255
    filled = fill_black(x, black)
    assert torch.equal(filled[:, :, :, :16], x[:, :, :, :16])  # the imagery is untouched
    assert torch.allclose(filled[:, :, :, 16:], x[:, :, :, :16].mean((2, 3), keepdim=True).expand(-1, -1, 32, 16), atol=1e-6)
    assert torch.equal(
        fill_black(torch.zeros(1, 3, 8, 8), torch.ones(1, 1, 8, 8, dtype=torch.bool)), torch.zeros(1, 3, 8, 8)
    )  # nothing to average


def test_an_image_that_is_half_black_is_not_made_brighter_or_darker_by_a_style_swap_of_a_full_one() -> None:
    class Always(Augment):
        STYLE_SHARE, LOOK_SHARE = 1.0, 0.0

    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    half = picture((0.5, 0.45, 0.4))
    half[:, :, :, 16:] = 0
    full = picture((0.5, 0.45, 0.4), seed=3)
    batch = torch.cat([half, full])
    out, _ = Always(torch.device("cpu"), compiled=False).apply(batch)
    seen_before, seen_after = half[:, :, :, :16].mean(), out[0:1, :, :, :16].mean()
    assert abs(seen_after / seen_before - 1) < 0.15  # the colours of the imagery, not 2x because black was averaged in
    assert (out[0:1, :, :, 16:] == 0).all()


def test_the_identity_cube_leaves_an_image_as_it_is() -> None:
    x = torch.rand(2, 3, 16, 16)
    cube = lut_of(Look()).unsqueeze(0).repeat(2, 1, 1, 1, 1)
    assert torch.allclose(apply_luts(x, cube, torch.ones(2)), x, atol=1e-5)


def test_a_cube_maps_colours_and_the_strength_blends_with_the_original() -> None:
    x = torch.rand(1, 3, 16, 16)
    invert = (1 - identity_grid()).permute(3, 0, 1, 2).unsqueeze(0)
    assert torch.allclose(apply_luts(x, invert, torch.ones(1)), 1 - x, atol=1e-4)
    assert torch.allclose(apply_luts(x, invert, torch.zeros(1)), x)
    assert torch.allclose(apply_luts(x, invert, torch.full((1,), 0.5)), torch.full_like(x, 0.5), atol=1e-4)


def test_every_look_changes_a_colour_and_keeps_it_in_range() -> None:
    colours = torch.rand(500, 3)
    for name, look in LOOKS.items():
        out = grade(colours, look)
        assert out.min() >= 0 and out.max() <= 1 and (out - colours).abs().mean() > 0.005, name
    assert torch.allclose(grade(colours, Look()), colours, atol=1e-6)


def test_the_looks_go_where_their_names_say() -> None:
    grey = torch.full((1, 3), 0.5)
    warm, cool = grade(grey, LOOKS["warm"])[0], grade(grey, LOOKS["cool"])[0]
    assert warm[0] > warm[2] and cool[2] > cool[0]  # warm: more red than blue, cool: the other way round
    colourful = torch.tensor([[0.8, 0.3, 0.2]])

    def spread(t: torch.Tensor) -> float:
        return (t.max() - t.min()).item()

    assert spread(grade(colourful, LOOKS["vivid"])) > spread(colourful) > spread(grade(colourful, LOOKS["overcast"]))
    assert grade(torch.zeros(1, 3), LOOKS["hazy"]).min() > 0.02  # the blacks are lifted


def write_cube(path: Path, size: int, transform: Callable[[float, float, float], tuple[float, float, float]]) -> None:
    lines = [f'# a test cube\nTITLE "test"\nLUT_3D_SIZE {size}\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1']
    for b in range(size):
        for g in range(size):
            for r in range(size):  # red varies fastest
                lines.append(" ".join(f"{v:.6f}" for v in transform(r / (size - 1), g / (size - 1), b / (size - 1))))
    path.write_text("\n".join(lines) + "\n")


def test_a_cube_file_is_read_as_a_lut(tmp_path: Path) -> None:
    write_cube(tmp_path / "swap.cube", LUT_SIZE, lambda r, g, b: (b, g, r))  # red and blue exchanged
    cube = read_cube(tmp_path / "swap.cube")
    assert cube.shape == (3, LUT_SIZE, LUT_SIZE, LUT_SIZE)
    x = torch.rand(1, 3, 8, 8)
    assert torch.allclose(apply_luts(x, cube.unsqueeze(0), torch.ones(1)), x[:, [2, 1, 0]], atol=1e-4)


def test_a_cube_of_another_size_is_resampled_and_a_folder_is_read_by_name(tmp_path: Path) -> None:
    write_cube(tmp_path / "invert.cube", 9, lambda r, g, b: (1 - r, 1 - g, 1 - b))
    write_cube(tmp_path / "other.cube", 5, lambda r, g, b: (r, g, b))
    cubes = load_cubes(tmp_path)
    assert list(cubes) == ["invert", "other"] and all(c.shape == (3, LUT_SIZE, LUT_SIZE, LUT_SIZE) for c in cubes.values())
    x = torch.rand(1, 3, 8, 8)
    assert torch.allclose(apply_luts(x, cubes["invert"].unsqueeze(0), torch.ones(1)), 1 - x, atol=1e-3)


def test_something_that_is_not_a_cube_is_refused(tmp_path: Path) -> None:
    (tmp_path / "bad.cube").write_text("LUT_3D_SIZE 4\n0 0 0\n")
    with pytest.raises(ValueError, match="not a 3D"):
        read_cube(tmp_path / "bad.cube")
    (tmp_path / "1d.cube").write_text("LUT_1D_SIZE 4\n0 0 0\n1 1 1\n")
    with pytest.raises(ValueError, match="not a 3D"):
        read_cube(tmp_path / "1d.cube")


def test_the_augmentation_uses_the_looks_and_the_style_of_other_images_and_keeps_the_range() -> None:
    class Always(Augment):
        STYLE_SHARE, LOOK_SHARE = 1.0, 1.0

    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    x = torch.cat([picture((0.2, 0.6, 0.2), seed=i) for i in range(6)] + [picture((0.8, 0.5, 0.2), seed=9 + i) for i in range(6)])
    always = Always(torch.device("cpu"), compiled=False)
    out, notes = always.apply(x, explain=True)
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert all(n.look in always.look_names and n.style_from is not None and 0 < n.style_amount <= 1 for n in notes)
    assert (out - x).abs().mean() > 0.03

    never = Augment(torch.device("cpu"), compiled=False)
    never.STYLE_SHARE = never.LOOK_SHARE = 0.0
    assert all(n.look is None and n.style_from is None for n in never.apply(x, explain=True)[1])


def test_extra_cubes_are_looks_too(tmp_path: Path) -> None:
    write_cube(tmp_path / "invert.cube", LUT_SIZE, lambda r, g, b: (1 - r, 1 - g, 1 - b))
    augment = Augment(torch.device("cpu"), compiled=False, cubes=load_cubes(tmp_path))
    assert augment.look_names[-1] == "invert" and len(augment.look_names) == len(LOOKS) + 1


def test_black_pixels_stay_black_whatever_the_colour_changes_do() -> None:
    class Always(Augment):
        STYLE_SHARE, LOOK_SHARE = 1.0, 1.0

    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    x = torch.cat([picture((0.2, 0.6, 0.2), seed=i) for i in range(4)] + [picture((0.8, 0.5, 0.2), seed=9 + i) for i in range(4)])
    x[:, :, :, 20:] = 0  # no imagery on the right
    x[:2, :, 5:9, 5:9] = 2 / 255  # and a pixel patch that is black as the nodata step counts it
    out, _ = Always(torch.device("cpu"), compiled=False).apply(x)
    assert (out[:, :, :, 20:] == 0).all() and (out[:2, :, 5:9, 5:9] == 0).all()
    assert (out[:, :, :, :20] - x[:, :, :, :20]).abs().mean() > 0.03  # while the rest is changed
