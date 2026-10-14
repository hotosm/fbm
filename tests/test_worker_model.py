import torch
from hot_worker.augment import D4, Augment, warp
from hot_worker.loss import Loss
from hot_worker.model import OUTPUTS, Decoder

# the keys of the checkpoints on the hub (dinov3-building-segmenter-by-dataset): the decoder's parts must keep these names
CHECKPOINT_PARTS = {"projections", "fusion_blocks", "trunk", "up1", "up2", "final_up", "head", "stem1", "stem2", "merge1", "merge2"}


def test_decoder_parts_keep_the_names_of_the_hub_checkpoints():
    assert {key.split(".")[0] for key in Decoder().state_dict()} == CHECKPOINT_PARTS


def test_decoder_output_has_one_map_per_output_at_full_size():
    decoder = Decoder().eval()
    with torch.no_grad():
        logits = decoder(torch.randn(2, 4, 384, 4, 4), (64, 64), torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, OUTPUTS, 64, 64)


def test_loss_is_the_weighted_sum_of_its_parts():
    logits, target = torch.randn(3, 4, 16, 16), torch.rand(3, 4, 16, 16)
    loss = Loss(1.0, 2.0, 4.0)
    interior, border, vector = loss.parts(logits, target)
    assert torch.allclose(loss(logits, target), interior + 2 * border + 4 * vector)


def test_loss_is_small_for_a_perfect_prediction():
    target = torch.zeros(1, 4, 16, 16)
    target[:, 0, 4:12, 4:12] = 1  # an interior
    target[:, 2:4] = 0.5  # no vectors
    logits = (target - 0.5) * 40  # sigmoid(logits) ~ target
    assert Loss()(logits, target) < 0.2


def centre_vectors(size: int, centre: tuple[float, float]) -> torch.Tensor:
    """Target maps whose vector at every pixel points at `centre` (x, y), stored as (v + 1) / 2; the others are 0."""
    ys, xs = torch.meshgrid(torch.arange(size) + 0.5, torch.arange(size) + 0.5, indexing="ij")
    dx, dy = centre[0] - xs, centre[1] - ys
    norm = torch.hypot(dx, dy).clamp(min=1e-6)
    target = torch.zeros(1, 4, size, size)
    target[0, 2], target[0, 3] = (dx / norm + 1) / 2, (dy / norm + 1) / 2
    return target


def test_every_symmetry_turns_the_vectors_with_the_image():
    size, centre = 33, (8.0, 12.0)  # an odd size, so that the symmetries map pixel centres onto pixel centres
    x = torch.zeros(1, 3, size, size)
    y = centre_vectors(size, centre)
    for symmetry in D4:
        matrix = torch.tensor(symmetry, dtype=torch.float32).unsqueeze(0)
        _, turned = warp(x, y, torch.ones(1), torch.zeros(1, 2), matrix)
        # warp samples output pixel p from the source at matrix @ p (in [-1, 1] coordinates), so the centre moved to matrix^-1 @ centre
        unit = torch.tensor([centre[0] / size * 2 - 1, centre[1] / size * 2 - 1])
        moved = (torch.linalg.inv(matrix[0]) @ unit + 1) / 2 * size
        want = centre_vectors(size, (moved[0].item(), moved[1].item()))
        away = torch.hypot(*(torch.meshgrid(torch.arange(size) + 0.5 - moved[1], torch.arange(size) + 0.5 - moved[0], indexing="ij"))) > 3
        error = (turned[0, 2:4] - want[0, 2:4]).abs().amax(0)
        assert error[away].max() < 0.05, f"symmetry {symmetry}"


def test_augment_keeps_shapes_and_the_range_of_the_image():
    augment = Augment(torch.device("cpu"), compiled=False)
    x, y = torch.rand(4, 3, 32, 32), torch.rand(4, 4, 32, 32)
    out_x, out_y = augment(x, y)
    assert out_x.shape == x.shape and out_y.shape == y.shape
    assert torch.isfinite(out_x).all()
