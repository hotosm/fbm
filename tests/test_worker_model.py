import pytest
import torch
from hot_worker import recipe
from hot_worker.augment import Augment
from hot_worker.config import ENCODER_DIM, ENCODER_TAPS, RESNET_DIMS, Config
from hot_worker.loss import Loss
from hot_worker.model import DIM, FUSED_DIMS, OUTPUTS, Decoder, Encoders, HrNet, Networks, ResNet, encode_both, encode_stages, pads_of
from transformers import DINOv3ConvNextConfig, DINOv3ConvNextModel
from worker_data import FakeConvNet, FakeVit

STAGE_DIMS = (1536, 768, 384, 192)  # the ConvNeXt-L of v1.0-c, whose decoders the prediction code still loads

# the keys of the checkpoints on the hub (LundAISociety/hot-models): the decoder's parts must keep these names
CHECKPOINT_PARTS = {"projections", "fusion_blocks", "trunk", "up1", "up2", "final_up", "head", "stem1", "stem2", "merge1", "merge2"}


def test_decoder_parts_keep_the_names_of_the_hub_checkpoints() -> None:
    assert {key.split(".")[0] for key in Decoder().state_dict()} == CHECKPOINT_PARTS


def test_decoder_output_has_one_map_per_output_at_full_size() -> None:
    decoder = Decoder().eval()
    with torch.no_grad():
        logits = decoder(torch.randn(2, 4, 384, 4, 4), (64, 64), torch.randn(2, 3, 64, 64))
    assert logits.shape == (2, OUTPUTS, 64, 64)


def test_loss_is_the_weighted_sum_of_its_parts() -> None:
    logits, target = torch.randn(3, 3, 16, 16), torch.rand(3, 3, 16, 16)
    loss = Loss(1.0, 4.0)
    interior, vector = loss.parts(logits, target)
    assert torch.allclose(loss(logits, target), interior + 4 * vector)


def test_loss_is_small_for_a_perfect_prediction() -> None:
    target = torch.zeros(1, 3, 16, 16)
    target[:, 0, 4:12, 4:12] = 1  # an interior
    target[:, 1:3] = 0.5  # no vectors
    logits = (target - 0.5) * 40  # sigmoid(logits) ~ target
    assert Loss()(logits, target) < 0.2


def test_the_colour_and_noise_keep_the_shape_of_the_batch() -> None:
    augment = Augment(torch.device("cpu"), compiled=False)
    x = torch.rand(4, 3, 32, 32)
    out = augment(x)
    assert out.shape == x.shape and torch.isfinite(out).all()


def reference_soft(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """The loss of a soft map (the interior) as it was written before weights and masks, the formula of dinov3-hot's run.py."""
    prob = torch.sigmoid(logits)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    return bce + 1 - (2 * (prob * target).sum((0, 2, 3)) + smooth) / (prob.sum((0, 2, 3)) + target.sum((0, 2, 3)) + smooth)


def test_without_weights_and_mask_the_loss_is_the_original_one() -> None:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    logits, target = torch.randn(3, 3, 16, 16), torch.rand(3, 3, 16, 16)
    loss = Loss()
    assert torch.allclose(loss.soft(logits[:, 0:1], target[:, 0:1]), reference_soft(logits[:, 0:1], target[:, 0:1]), atol=1e-6)
    ones = torch.ones(3, 2), torch.ones(3, 2, 16, 16)
    assert torch.allclose(loss(logits, target), loss(logits, target, *ones), atol=1e-5)  # a weight of 1 and a mask of 1 change nothing


def test_a_sample_with_weight_zero_counts_for_nothing() -> None:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    logits, target = torch.randn(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    weights = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    changed = logits.clone()
    changed[1] += 5  # whatever the model says about the second sample
    loss = Loss()
    assert torch.allclose(loss(logits, target, weights), loss(changed, target, weights))
    assert loss(logits, target, torch.zeros(2, 2)) == 0


def test_the_weights_make_a_weighted_mean_so_the_same_weight_everywhere_changes_nothing() -> None:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    logits, target = torch.randn(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    loss = Loss()
    plain = loss.parts(logits, target)
    quarter = loss.parts(logits, target, torch.full((2, 2), 0.25))
    assert torch.allclose(quarter[1], plain[1], atol=1e-6)  # the vector: exact
    assert torch.allclose(quarter[0], plain[0], atol=5e-3)  # bce + dice: only the smoothing of the dice sees the scale (more on a tiny batch)


def test_with_weight_zero_on_one_sample_the_loss_is_that_of_the_others() -> None:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    logits, target = torch.randn(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    loss = Loss()
    weights = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
    assert torch.allclose(loss.parts(logits, target, weights), loss.parts(logits[:1], target[:1]), atol=1e-6)


def test_pixels_that_are_not_valid_count_for_nothing() -> None:
    torch.manual_seed(0)  # pyright: ignore[reportUnknownMemberType]  # torch leaves manual_seed's seed unannotated
    logits, target = torch.randn(2, 3, 16, 16), torch.rand(2, 3, 16, 16)
    valid = torch.ones(2, 2, 16, 16)
    valid[:, :, :, 8:] = 0  # the right half is not known
    changed = logits.clone()
    changed[..., 8:] += 5
    loss = Loss()
    assert torch.allclose(loss(logits, target, valid=valid), loss(changed, target, valid=valid))
    assert loss(logits, target, valid=torch.zeros(2, 2, 16, 16)) == 0  # and a batch with nothing known is not a NaN


def test_the_decoder_is_wide_and_its_width_can_be_read_back_from_the_weights() -> None:
    wide, narrow = Decoder(), Decoder(fine=1)  # narrow: the models before v0.4-lr-wide, which the prediction code still loads
    assert {key.split(".")[0] for key in narrow.state_dict()} == CHECKPOINT_PARTS
    assert sum(p.numel() for p in wide.parameters()) > sum(p.numel() for p in narrow.parameters())
    for decoder in (wide, narrow):
        state = decoder.state_dict()
        fine = state["up1.conv.block.0.weight"].shape[0] // 64  # as predictions.models.by_dataset reads it
        Decoder(fine=fine).load_state_dict(state)  # strict: every key and shape matches
    assert wide.state_dict()["up1.conv.block.0.weight"].shape[0] // 64 == 2
    with torch.no_grad():
        assert wide.eval()(torch.randn(1, 4, 384, 4, 4), (64, 64), torch.randn(1, 3, 64, 64)).shape == (1, OUTPUTS, 64, 64)


def test_a_decoder_of_any_width_is_rebuilt_from_its_weights() -> None:
    for dim, hidden, fine in ((DIM, 128, 2), (DIM, 128, 1), (DIM, 256, 2), (DIM, 256, 4), (1024, 192, 2)):
        decoder = Decoder(dim=dim, hidden=hidden, fine=fine).eval()
        again = Decoder.from_state(decoder.state_dict()).eval()  # strict: every key and shape matches
        assert again.projections[0].weight.shape == decoder.projections[0].weight.shape
        assert sum(p.numel() for p in again.parameters()) == sum(p.numel() for p in decoder.parameters())


def stages(batch: int, size: int) -> list[torch.Tensor]:
    """Maps of the shapes of a ConvNeXt-L's stages for an image of `size` px, the deepest first."""
    return [torch.randn(batch, dim, size // stride, size // stride) for dim, stride in zip(STAGE_DIMS, (32, 16, 8, 4), strict=True)]


def test_the_decoder_fuses_maps_of_different_sizes_and_channels() -> None:
    decoder = Decoder(dim=STAGE_DIMS, normalise=True).eval()
    with torch.no_grad():
        assert decoder(stages(2, 64), (64, 64), torch.randn(2, 3, 64, 64)).shape == (2, OUTPUTS, 64, 64)


def test_the_normalised_inputs_are_in_the_weights_and_the_decoder_is_rebuilt_with_them() -> None:
    decoder = Decoder(dim=STAGE_DIMS, normalise=True)
    decoder.train()(stages(4, 64), (64, 64), torch.randn(4, 3, 64, 64))  # the statistics are collected in training
    state = decoder.state_dict()
    assert {"input_norms.0.running_mean", "input_norms.3.running_var"} <= state.keys() and not any(k.endswith("input_norms.0.weight") for k in state)
    again = Decoder.from_state(state)
    assert [again.state_dict()[f"projections.{i}.weight"].shape[1] for i in range(4)] == list(STAGE_DIMS)
    assert torch.equal(again.state_dict()["input_norms.0.running_mean"], state["input_norms.0.running_mean"])
    assert not torch.equal(state["input_norms.0.running_mean"], torch.zeros(STAGE_DIMS[0]))  # and they are not the initial ones


def test_a_decoder_without_normalised_inputs_has_no_extra_weights() -> None:
    assert not any(key.startswith("input_norms") for key in Decoder().state_dict())  # the checkpoints on the hub load unchanged
    assert Decoder.from_state(Decoder(dim=1024).state_dict()).input_norms[0].__class__ is torch.nn.Identity


def test_both_encoders_give_the_maps_the_decoder_fuses_in_order() -> None:
    size = 64
    image = torch.randn(2, 3, size, size)
    maps = [m.float() for m in encode_both(FakeVit(size // 16), FakeConvNet(), image, size // 16, ENCODER_TAPS, ENCODER_DIM)]
    assert [m.shape[1] for m in maps] == list(FUSED_DIMS)
    assert [m.shape[-1] for m in maps] == [size // 32, *[size // 16] * len(ENCODER_TAPS), size // 16, size // 8, size // 4]  # each at its size or finer than the one before
    decoder = Decoder(dim=FUSED_DIMS, normalise=True)
    decoder.train()(maps, (size, size), image)  # the statistics of the normalised inputs are collected
    again = Decoder.from_state(decoder.state_dict()).eval()  # strict: every key and shape matches
    with torch.no_grad():
        assert again(maps, (size, size), image).shape == (2, OUTPUTS, size, size)


def test_the_vit_can_see_the_image_enlarged() -> None:
    size = 64
    image = torch.randn(2, 3, size, size)
    maps = [m.float() for m in encode_both(FakeVit(2 * size // 16), FakeConvNet(), image, size // 16, ENCODER_TAPS, ENCODER_DIM, vit_input_px=2 * size)]
    assert [m.shape[-1] for m in maps[1 : 1 + len(ENCODER_TAPS)]] == [2 * size // 16] * len(ENCODER_TAPS)  # 1/8 of the tile: twice the tokens a side
    assert maps[0].shape[-1] == size // 32 and maps[-1].shape[-1] == size // 4  # the ConvNeXt's maps are the same


def test_the_networks_predict_maps_for_the_tile_and_the_surroundings_the_encoders_see(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recipe, "SURROUND", 32)
    monkeypatch.setattr(recipe, "HEAVY_SURROUND", 32)  # as v1.1-e: the encoders see the surroundings too
    monkeypatch.setattr(recipe, "VIT_INPUT_PX", 0)
    monkeypatch.setattr(recipe, "CONVNEXT_PX", 0)
    cfg = Config(dataset="x", img_size=64)
    assert cfg.input_px == 128 and cfg.vit_px == 128 and cfg.grid == 8  # the ViT's tokens cover the surroundings as well
    nets = Networks(cfg, torch.device("cpu"), FakeVit(128 // 16), FakeConvNet(), Decoder(dim=FUSED_DIMS, normalise=True), compiled=False)
    with torch.no_grad():
        assert nets.logits(torch.randn(2, 3, 128, 128)).shape == (2, OUTPUTS, 128, 128)  # a map for every pixel of the picture


def test_gradients_reach_the_convnext_and_not_the_vit() -> None:
    size = 64
    image = torch.randn(2, 3, size, size)
    vit, convnext = FakeVit(size // 16), FakeConvNet()
    vit.project.requires_grad_(True)  # even if the ViT had weights that could learn, nothing is computed for them
    maps = encode_both(vit, convnext, image, size // 16, ENCODER_TAPS, ENCODER_DIM)
    torch.stack([m.float().sum() for m in maps]).sum().backward()  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves backward partly unknown
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in convnext.parameters())
    assert all(p.grad is None for p in vit.parameters())


def test_a_convnext_gives_its_four_stages_deepest_first() -> None:
    """The contract of transformers that `encode_stages` relies on: the image in front of the stages, which come at 1/4 .. 1/32."""
    config = DINOv3ConvNextConfig(hidden_sizes=[8, 16, 32, 64], depths=[1, 1, 1, 1])
    net = DINOv3ConvNextModel(config).eval().bfloat16()
    maps = encode_stages(net, torch.randn(2, 3, 64, 64))  # pyright: ignore[reportArgumentType]  # the Protocol of the ones that are used
    assert [tuple(m.shape) for m in maps] == [(2, 64, 2, 2), (2, 32, 4, 4), (2, 16, 8, 8), (2, 8, 16, 16)]


def test_an_hrnet_gives_its_four_branches_deepest_first_like_a_convnext_gives_its_stages() -> None:
    net = HrNet("hrnet_w18_small_v2", torch.float32, pretrained=False).eval()  # widths 18, 36, 72, 144
    maps = encode_stages(net, torch.randn(2, 3, 64, 64))
    assert [tuple(m.shape) for m in maps] == [(2, 144, 2, 2), (2, 72, 4, 4), (2, 36, 8, 8), (2, 18, 16, 16)]
    assert net.dtype == torch.float32


def test_the_resnet_gives_four_maps_of_the_window_deepest_first() -> None:
    maps = ResNet("resnet18", pretrained=False)(torch.randn(1, 3, 320, 320))
    assert [tuple(m.shape[1:]) for m in maps] == [(dim, 320 // stride, 320 // stride) for dim, stride in zip(RESNET_DIMS, (32, 16, 8, 4), strict=True)]


def test_a_decoder_with_the_resnets_maps_starts_as_one_without_them_and_pads_the_maps_of_the_tile() -> None:
    sizes = (16, 16, 16, 16, 16, 32, 64, 64)  # the maps of a 256 px tile: the ConvNeXt at 512 px, the ViT's taps
    features = [torch.randn(1, dim, size, size) for dim, size in zip(FUSED_DIMS, sizes, strict=True)]
    pads = pads_of(features, 32, 256)  # a 320 px window: 32 px on every side
    assert pads == [2, 2, 2, 2, 2, 4, 8, 8]
    extras = [torch.randn(1, dim, 320 // stride, 320 // stride) for dim, stride in zip(RESNET_DIMS, (32, 16, 8, 4), strict=True)]
    plain = Decoder(dim=FUSED_DIMS, normalise=True).eval()
    with_resnet = Decoder(dim=FUSED_DIMS, normalise=True, extra_dims=RESNET_DIMS).eval()
    with_resnet.load_state_dict({**with_resnet.state_dict(), **plain.state_dict()})  # the extra projections stay at zero
    image = torch.randn(1, 3, 320, 320)
    with torch.no_grad():
        a, b = plain(features, (320, 320), image, pads=pads), with_resnet(features, (320, 320), image, extras, pads)
        assert a.shape == (1, OUTPUTS, 320, 320) and torch.allclose(a, b)
        state = with_resnet.state_dict()
        state["extra_projections.3.weight"] = torch.randn_like(state["extra_projections.3.weight"])  # trained: the finest map of the ResNet counts
        with_resnet.load_state_dict(state)
        assert not torch.allclose(a, with_resnet(features, (320, 320), image, extras, pads))
    again = Decoder.from_state(with_resnet.state_dict())  # the extra maps are read back from the weights
    assert [again.state_dict()[f"extra_projections.{i}.weight"].shape[1] for i in range(4)] == list(RESNET_DIMS)


def test_the_encoders_are_saved_as_one_state_dict_and_read_back_by_part() -> None:
    first, second = Encoders(FakeConvNet(), ResNet("resnet18", pretrained=False)), Encoders(FakeConvNet(), ResNet("resnet18", pretrained=False))
    state = first.state_dict()
    assert {key.split(".")[0] for key in state} == {"convnext", "resnet"}
    second.load_state_dict(state)
    assert all(torch.equal(a, b) for a, b in zip(state.values(), second.state_dict().values(), strict=True))
