"""The frozen DINOv3 ViT-L and the conv encoder (a DINOv3 ConvNeXt-T, or a timm HRNet), the decoder that is trained on the features of both, and the compiled forward pass. The
prediction code loads the models of the other encoders with the same parts.

The names of the decoder's parts are the keys of the checkpoints on the hub, so they must not change.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import recipe
from .config import CONV_ENCODER, DIM, ENCODER_DIM, ENCODER_TAPS, PATCH, RESNET_DIMS, STAGE_DIMS, TAPS, VIT_ENCODER, Config
from .config import VIT as VIT  # noqa: PLC0414  (re-exported: the prediction code reads it from here)

MEAN, STD = (
    (0.485, 0.456, 0.406),
    (0.229, 0.224, 0.225),
)  # ImageNet, which the encoders were trained with
REGISTERS = 4  # tokens after the class token that are no patches
OUTPUTS = 3  # maps the decoder predicts: interior, and the x and y of the vector (the models before v1.1-b had a perimeter map too)
OUTPUT = "3 maps: interior, vector x, vector y (sigmoid), no border"  # in config.json, where predictions.watersheds.kind_of reads the kind
FINETUNED = "convnext"  # in config.json when the run trained the ConvNeXt: its weights are next to the decoder's (encoder.pt), and the prediction code loads them
FINETUNED_WITH_RESNET = "convnext+resnet"  # when it trained a ResNet with it (v1.1-g): encoder.pt holds both, their keys starting with `convnext.` and `resnet.` (`Encoders`)
# channels of the maps the decoder fuses, in order (`encode_both`): the ConvNeXt's 1/32, the ViT's taps at 1/16, the ConvNeXt's 1/16, 1/8 and 1/4
FUSED_DIMS = (STAGE_DIMS[0], *(ENCODER_DIM,) * len(ENCODER_TAPS), *STAGE_DIMS[1:])
CONV_MAPS = (0, *range(1 + len(ENCODER_TAPS), len(FUSED_DIMS)))  # their positions that are the conv encoder's: the deepest stage, then the three finest
EXTRA_AT = CONV_MAPS  # the ResNet's four maps (deepest first) are added to the conv encoder's, at the same depth


def _norm(c: int, groups: int = 32) -> nn.GroupNorm:
    return nn.GroupNorm(min(groups, c), c)


class ConvBlock(nn.Module):
    """Two 3x3 convs with a residual shortcut. The layers (and so the checkpoint keys block.0 .. block.4) are those of every published model."""

    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inp, out, 3, padding=1, bias=False), _norm(out), nn.GELU(), nn.Conv2d(out, out, 3, padding=1, bias=False), _norm(out)
        )
        self.act = nn.GELU()
        self.shortcut = nn.Conv2d(inp, out, 1, bias=False) if inp != out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.block(x) + self.shortcut(x))


class Up(nn.Module):
    """Bilinear resize to an explicit size, then a ConvBlock."""

    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.conv = ConvBlock(inp, out)

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        return self.conv(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


def _resized(y: Tensor, like: Tensor) -> Tensor:
    """`y` at the size of the maps `like`, bilinear (itself when it already has that size)."""
    if y.shape[-2:] == like.shape[-2:]:
        return y
    return F.interpolate(y, size=like.shape[-2:], mode="bilinear", align_corners=False)


class Decoder(nn.Module):
    """The feature maps of the encoders -> logits (B, outputs, H, W): a ViT's (B, 4, 384, g, g), all of one size, or a list of maps of
    different sizes and channels (a ConvNeXt's four stages, or the maps of both encoders, `encode_both`).

    The maps are fused in the order they come in, each added to the fused ones so far enlarged to its size: a ViT's from the shallowest
    block, a ConvNeXt's from the deepest stage, so that the trunk works at the size of the finest stage (1/4). The raw image still joins
    at 1/4 and 1/2 of the output size, for the detail that a patch or a stage's stride loses. The output is the native tile
    resolution: a skip at full size would add nothing.
    """

    def __init__(
        self,
        dim: int | tuple[int, ...] = DIM,
        hidden: int = recipe.DECODER_HIDDEN,
        taps: int = len(TAPS),
        out: int = OUTPUTS,
        fine: int = recipe.DECODER_FINE,
        normalise: bool = False,
        extra_dims: tuple[int, ...] = (),
    ) -> None:
        """`fine` multiplies the channels of the stages at 1/4, 1/2 and full size: 2 since v0.4-lr-wide (2.93M parameters), 1 in
        the models before it (2.25M), which the prediction code still loads. `hidden` is the width of the trunk that fuses the
        encoder's maps: 128 in every published model except two experiment runs. `normalise` puts a BatchNorm without parameters in
        front of each map's projection: a ViT's maps come out of its LayerNorm, a ConvNeXt's do not, and one channel of its 1/16 stage
        is some 100 times the others. `extra_dims` are the channels of the maps of a second conv encoder (v1.1-g's ResNet) that are added to the conv encoder's, at `EXTRA_AT`, through projections that
        start at zero: the decoder starts as it is without them. `from_state` reads all of these back from the weights."""
        super().__init__()
        c1, c2, c3 = 64 * fine, 32 * fine, 16 * fine
        dims = (dim,) * taps if isinstance(dim, int) else tuple(dim)
        self.input_norms = nn.ModuleList(nn.BatchNorm2d(d, affine=False) if normalise else nn.Identity() for d in dims)  # no weights in the models without it
        self.projections = nn.ModuleList(nn.Conv2d(d, hidden, 1, bias=False) for d in dims)
        self.fusion_blocks = nn.ModuleList(ConvBlock(hidden, hidden) for _ in dims)  # a block after each tap
        self.extra_norms = nn.ModuleList(nn.BatchNorm2d(d, affine=False) if normalise else nn.Identity() for d in extra_dims)
        projections = [nn.Conv2d(d, hidden, 1, bias=False) for d in extra_dims]
        for projection in projections:
            nn.init.zeros_(projection.weight)
        self.extra_projections = nn.ModuleList(projections)
        self.trunk = nn.Sequential(ConvBlock(hidden, hidden), ConvBlock(hidden, hidden))
        self.up1 = Up(hidden, c1)
        self.up2 = Up(c1, c2)
        self.final_up = Up(c2, c3)
        self.head = nn.Conv2d(c3, out, 1)
        self.stem1 = nn.Sequential(nn.Conv2d(3, c3, 3, 2, 1, bias=False), _norm(c3, 8), nn.GELU())
        self.stem2 = nn.Sequential(nn.Conv2d(c3, c2, 3, 2, 1, bias=False), _norm(c2, 8), nn.GELU())
        self.merge1 = ConvBlock(c1 + c2, c1)
        self.merge2 = ConvBlock(c2 + c3, c2)

    @classmethod
    def from_state(cls, state: dict[str, Tensor]) -> "Decoder":
        """A decoder of the widths of `state` (each tap's channels, the trunk's, and `fine`, and whether it normalises its inputs), with the weights loaded."""
        dims = tuple(state[f"projections.{i}.weight"].shape[1] for i in range(sum(k.startswith("projections.") for k in state)))
        hidden = state["projections.0.weight"].shape[0]
        fine = state["stem1.0.weight"].shape[0] // 16  # c3 = 16 * fine
        normalise = "input_norms.0.running_mean" in state
        extra = tuple(state[f"extra_projections.{i}.weight"].shape[1] for i in range(sum(k.startswith("extra_projections.") for k in state)))
        decoder = cls(dim=dims, hidden=hidden, fine=fine, out=state["head.weight"].shape[0], normalise=normalise, extra_dims=extra)  # 4 maps, or 3 in the models that predict contact dams or a depth
        decoder.load_state_dict(state)
        return decoder

    def forward(
        self, features: Tensor | list[Tensor], size: tuple[int, int], image: Tensor, extras: Sequence[Tensor] = (), pads: Sequence[int] = ()
    ) -> Tensor:
        """`features` (B, taps, 384, g, g) or a list of (B, dim_i, g_i, g_i); `size` the (H, W) of the logits; `image` (B, 3, H, W), normalised.
        `pads` are the cells of zeros that each map of `features` gets on every side (after its projection), for the encoders that see the tile alone while the maps cover its surroundings too;
        `extras` are the maps of the second conv encoder (deepest first), each added to the map at `EXTRA_AT`, enlarged to its size."""
        taps = features.unbind(1) if isinstance(features, Tensor) else features
        maps = [projection(norm(tap)) for norm, projection, tap in zip(self.input_norms, self.projections, taps, strict=True)]
        maps = [F.pad(m, (pad,) * 4) if pad else m for m, pad in zip(maps, (*pads, *(0,) * len(maps)), strict=False)]
        for at, norm, projection, extra in zip(EXTRA_AT, self.extra_norms, self.extra_projections, extras, strict=False):
            maps[at] = maps[at] + _resized(projection(norm(extra)), maps[at])
        y = self.fusion_blocks[0](maps[0])
        for block, x in zip(self.fusion_blocks[1:], maps[1:], strict=True):
            y = block(_resized(y, x) + x)
        y = self.trunk(y)
        height, width = size
        y = self.up1(y, (height // 4, width // 4))
        half = self.stem1(image)
        y = self.merge1(torch.cat([y, self.stem2(half)], 1))
        y = self.up2(y, (height // 2, width // 2))
        y = self.merge2(torch.cat([y, half], 1))
        return self.head(self.final_up(y, (height, width)))


class Layer(Protocol):
    def __call__(self, hidden: Tensor, *, position_embeddings: tuple[Tensor, Tensor]) -> Tensor: ...


class Layers(Protocol):
    layer: Sequence[Layer]


class Hidden(Protocol):
    hidden_states: tuple[Tensor, ...]


class ConvNet(Protocol):
    """The parts of the transformers DINOv3 ConvNeXt that are used; transformers does not type them."""

    @property
    def dtype(self) -> torch.dtype: ...

    def __call__(self, *, pixel_values: Tensor, output_hidden_states: bool) -> Hidden: ...
    def parameters(self) -> Iterator[nn.Parameter]: ...
    def state_dict(self) -> dict[str, Tensor]: ...
    def load_state_dict(self, state_dict: Mapping[str, Tensor]) -> object: ...
    def to(self, device: torch.device) -> Self: ...
    def eval(self) -> Self: ...
    def requires_grad_(self, requires_grad: bool = True) -> Self: ...


class Backbone(ConvNet, Protocol):
    """The parts of the transformers DINOv3 ViT that are used, on top of those of the ConvNeXt."""

    model: Layers

    def norm(self, hidden: Tensor) -> Tensor: ...
    def embeddings(self, x: Tensor) -> Tensor: ...
    def rope_embeddings(self, x: Tensor) -> tuple[Tensor, Tensor]: ...


def _pretrained(name: str, attn_implementation: str | None) -> Backbone:
    from transformers import AutoModel

    extra = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    return AutoModel.from_pretrained(name, dtype=torch.bfloat16, **extra)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # transformers does not type the model it builds


def load_vit(device: torch.device, taps: tuple[int, ...] | None = None, repo: str = VIT) -> Backbone:
    """The frozen backbone in bf16 (the ViT-S/16 unless `repo` names another); with `taps` it keeps only the blocks up to the last of them (a truncated ViT runs fewer blocks)."""
    model = _pretrained(repo, "sdpa")
    if taps is not None:
        model.model.layer = model.model.layer[: max(taps) + 1]
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode(vit: Backbone, x: Tensor, grid: int, taps: tuple[int, ...] = TAPS, dim: int = DIM) -> Tensor:
    """Normalised images (B, 3, S, S) -> (B, taps, dim, grid, grid).

    The final LayerNorm is applied to each tapped block and the class and register tokens are dropped, which is what the
    shipped checkpoint was trained on.
    """
    hidden = vit(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states
    maps = [vit.norm(hidden[tap + 1])[:, 1 + REGISTERS :].reshape(len(x), grid, grid, dim).permute(0, 3, 1, 2) for tap in taps]
    return torch.stack(maps, 1)


def _pretrained_convnext(name: str, dtype: torch.dtype) -> ConvNet:
    from transformers import AutoModel

    return AutoModel.from_pretrained(name, dtype=dtype)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # transformers does not type the model it builds


@dataclass
class Stages:
    """What `HrNet` returns: the maps of its four branches, as transformers' `hidden_states`."""

    hidden_states: tuple[Tensor, ...]


class HrNet(nn.Module):
    """A timm HRNet used as the transformers ConvNeXt is (`ConvNet`): its branch outputs, at 1/4, 1/8, 1/16 and 1/32 of the image, with `config.CONV_DIMS` channels (the maps HRNetV2's
    segmentation head takes; not the classifier's channel-expanding layers)."""

    def __init__(self, name: str, dtype: torch.dtype, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.net = timm.create_model(name, pretrained=pretrained, features_only=True, feature_location="", out_indices=(1, 2, 3, 4)).to(dtype)

    @property
    def dtype(self) -> torch.dtype:
        return next(self.net.parameters()).dtype

    def forward(self, *, pixel_values: Tensor, output_hidden_states: bool) -> Stages:
        return Stages(tuple(self.net(pixel_values)))


def load_convnext(device: torch.device, repo: str = CONV_ENCODER, trainable: bool = False) -> ConvNet:
    """The conv encoder (`repo`: a DINOv3 ConvNeXt of the hub, or `timm/<name>` for an HRNet): frozen in bf16, or to be trained in fp32 (a bf16 weight cannot take the small steps of a
    low learning rate: they round away; the forward pass is bf16 either way, under autocast). A ConvNeXt has no attention, so no attn_implementation (transformers refuses "sdpa" for it).
    Always in eval mode: no drop path, its LayerNorms have no statistics, and an HRNet's BatchNorms keep those of its pretraining."""
    dtype = torch.float32 if trainable else torch.bfloat16
    net = HrNet(repo.removeprefix("timm/"), dtype) if repo.startswith("timm/") else _pretrained_convnext(repo, dtype)
    return net.to(device).eval().requires_grad_(trainable)


class ResNet(nn.Module):
    """A timm ResNet (v1.1-g's, on the tile and its surroundings): its maps at 1/32, 1/16, 1/8 and 1/4 of the image, the deepest first, with `config.RESNET_DIMS` channels."""

    def __init__(self, name: str, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.net = timm.create_model(name, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))

    def forward(self, x: Tensor) -> list[Tensor]:
        return list(reversed(self.net(x)))


def load_resnet(device: torch.device, repo: str, pretrained: bool = True) -> ResNet:
    """The ResNet `timm/<name>`, to be trained in fp32 (the forward pass is bf16 under autocast). In eval mode, as the conv encoder: its BatchNorms keep the statistics of ImageNet."""
    return ResNet(repo.removeprefix("timm/"), pretrained).to(device).eval().requires_grad_(True)


def part_of(state: Mapping[str, Tensor], name: str) -> dict[str, Tensor]:
    """The weights of one of `Encoders`' parts from the pair's state dict: the keys that start with `name.`, without it."""
    return {key.removeprefix(name + "."): value for key, value in state.items() if key.startswith(name + ".")}


class Encoders:
    """The conv encoder and the ResNet that a run trains, saved and loaded as one state dict (keys `convnext.` and `resnet.`): `checkpoint` takes it for the encoder."""

    def __init__(self, convnext: ConvNet, resnet: ResNet) -> None:
        self.convnext, self.resnet = convnext, resnet

    def state_dict(self) -> dict[str, Tensor]:
        return {**{f"convnext.{k}": v for k, v in self.convnext.state_dict().items()}, **{f"resnet.{k}": v for k, v in self.resnet.state_dict().items()}}

    def load_state_dict(self, state_dict: Mapping[str, Tensor]) -> object:
        self.convnext.load_state_dict(part_of(state_dict, "convnext"))
        return self.resnet.load_state_dict(part_of(state_dict, "resnet"))


def encode_stages(net: ConvNet, x: Tensor) -> list[Tensor]:
    """Normalised images (B, 3, S, S) -> the maps of the four stages, the deepest first: (B, 768, S/32, S/32) to (B, 96, S/4, S/4) for a ConvNeXt-T.

    transformers puts the image itself in front of the stages (the last four are the stages whichever version it is). The final
    LayerNorm of the model is not applied: it is on the deepest stage only, and the decoder normalises every map.
    """
    stages = net(pixel_values=x.to(net.dtype), output_hidden_states=True).hidden_states[-4:]
    return list(reversed(stages))


def encode_both(
    vit: Backbone, net: ConvNet, x: Tensor, grid: int, taps: tuple[int, ...], dim: int, convnext_px: int = 0, vit_input_px: int = 0
) -> list[Tensor]:
    """Normalised images (B, 3, S, S) -> the maps of both encoders in the order the decoder fuses them (FUSED_DIMS): the ConvNeXt's deepest
    stage (1/32), the ViT's taps (1/16, `grid` tokens a side, the shallowest first), then the ConvNeXt's 1/16, 1/8 and 1/4 stages, so each
    map is added to what has been fused at its size or a coarser one. Gradients flow through the ConvNeXt, when it is trainable, and not
    through the ViT.

    With `convnext_px` (v1.1-d), the ConvNeXt sees the image enlarged to that many px (the ViT still sees it as it is): its stages come at `convnext_px` / 32, / 16, / 8 and / 4 px, and its
    1/4 stage, which is then finer than the decoder's 1/4 trunk, is averaged down to the size of the 1/4 stage of the image itself. With `vit_input_px` (v1.1-d+), the ViT sees the image enlarged
    to that many px too, so its taps come at `vit_input_px` / 16 tokens a side (`grid` is then ignored)."""
    enlarged = bool(convnext_px) and convnext_px != x.shape[-1]
    stages = encode_stages(net, F.interpolate(x, size=(convnext_px, convnext_px), mode="bilinear", align_corners=False) if enlarged else x)
    if enlarged:
        stages[-1] = F.avg_pool2d(stages[-1], convnext_px // x.shape[-1])
    if vit_input_px and vit_input_px != x.shape[-1]:
        x, grid = F.interpolate(x, size=(vit_input_px, vit_input_px), mode="bilinear", align_corners=False), vit_input_px // PATCH
    tokens = encode(vit, x, grid, taps, dim).to(torch.bfloat16)
    return [stages[0], *tokens.unbind(1), *stages[1:]]


def normalise(x: Tensor) -> Tensor:
    """Images in [0, 1] -> ImageNet-normalised."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def pads_of(features: Sequence[Tensor], outer: int, heavy_px: int) -> list[int]:
    """The cells of zeros that each map of `features` gets on every side to cover the `outer` px that the encoders do not see: `outer` in cells of that map, whose side covers `heavy_px`."""
    return [f.shape[-1] * outer // heavy_px for f in features]


class Networks:
    """The frozen ViT, the ConvNeXt (trained with the decoder) and the decoder, with the compiled versions that the training and validation loops call."""

    def __init__(
        self, cfg: Config, device: torch.device, vit: Backbone, convnext: ConvNet, decoder: Decoder, compiled: bool = True, resnet: ResNet | None = None
    ) -> None:
        self.cfg = cfg
        self.resnet = resnet  # trained with the decoder and the ConvNeXt (v1.1-g), or None
        self._resnet = torch.compile(resnet) if compiled and resnet is not None else resnet
        self.device = device
        self.decoder = decoder
        self.convnext = convnext  # the module whose weights are saved and trained; `_convnext` is the compiled one
        self._vit: Backbone = torch.compile(vit) if compiled else vit  # pyright: ignore[reportAttributeAccessIssue]  # the compiled module forwards the attributes
        self._convnext: ConvNet = torch.compile(convnext) if compiled else convnext  # pyright: ignore[reportAttributeAccessIssue]  # same
        self._decoder = torch.compile(decoder) if compiled else decoder

    @classmethod
    def load(cls, cfg: Config, device: torch.device) -> "Networks":
        """The encoders from the hub (the ConvNeXt to be trained) and a new decoder, which normalises every map (the ConvNeXt's are not normalised, see
        `Decoder`). NCHW: channels_last was 20% slower for this decoder, whose convs have 16-64 channels."""
        decoder = Decoder(dim=FUSED_DIMS, hidden=recipe.DECODER_HIDDEN, fine=recipe.DECODER_FINE, normalise=True, extra_dims=RESNET_DIMS if recipe.RESNET else ())
        resnet = load_resnet(device, recipe.RESNET) if recipe.RESNET else None
        return cls(cfg, device, load_vit(device, ENCODER_TAPS, VIT_ENCODER), load_convnext(device, trainable=True), decoder.to(device), resnet=resnet)

    @property
    def encoders(self) -> "Encoders | ConvNet":
        """What is saved as the encoder: the ConvNeXt, or the ConvNeXt and the ResNet together."""
        return self.convnext if self.resnet is None else Encoders(self.convnext, self.resnet)

    def logits(self, x: Tensor) -> Tensor:
        """Logits (B, OUTPUTS, I, I) of a normalised batch (B, 3, I, I), I = cfg.input_px: the tile and the `recipe.SURROUND` px around it, which the decoder predicts maps for as well. Computed in bf16.
        The ViT and the conv encoder see the central `cfg.heavy_px` px of it, resized to cfg.vit_px; the ResNet, when there is one, sees all of it."""
        cfg = self.cfg
        outer = (cfg.input_px - cfg.heavy_px) // 2  # px of the window that the ViT and the conv encoder do not see, on each side
        with torch.autocast(self.device.type, torch.bfloat16):
            seen = x[..., outer : cfg.input_px - outer, outer : cfg.input_px - outer]
            xs = seen if cfg.vit_px == cfg.heavy_px else F.interpolate(seen, size=(cfg.vit_px, cfg.vit_px), mode="bilinear", align_corners=False)
            features = encode_both(self._vit, self._convnext, xs, cfg.grid, ENCODER_TAPS, ENCODER_DIM, recipe.CONVNEXT_PX, recipe.VIT_INPUT_PX)
            extras: list[Tensor] = self._resnet(x) if self._resnet is not None else []
            return self._decoder(features, (cfg.input_px, cfg.input_px), x, extras, pads_of(features, outer, cfg.heavy_px))
