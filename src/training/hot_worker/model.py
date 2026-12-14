"""The frozen DINOv3 ViT, the decoder that is trained on its features, and the compiled forward pass. The ConvNeXt of v1.0-c is still
here for the prediction code.

The names of the decoder's parts are the keys of the checkpoints on the hub, so they must not change.
"""

from collections.abc import Sequence
from typing import Protocol, Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import recipe
from .config import DIM, ENCODER, ENCODER_DIM, ENCODER_TAPS, TAPS, Config
from .config import VIT as VIT  # noqa: PLC0414  (re-exported: the prediction code reads it from here)

MEAN, STD = (
    (0.485, 0.456, 0.406),
    (0.229, 0.224, 0.225),
)  # ImageNet, which the encoders were trained with
REGISTERS = 4  # tokens after the class token that are no patches
OUTPUTS = 4  # maps the decoder predicts: interior, border, and the x and y of the vector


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
    """The four feature maps of the encoder -> logits (B, 4, H, W): a ViT's (B, 4, 384, g, g), all of one size, or a ConvNeXt's list of
    maps of different sizes and channels.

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
    ) -> None:
        """`fine` multiplies the channels of the stages at 1/4, 1/2 and full size: 2 since v0.4-lr-wide (2.93M parameters), 1 in
        the models before it (2.25M), which the prediction code still loads. `hidden` is the width of the trunk that fuses the
        encoder's maps: 128 in every published model except two experiment runs. `normalise` puts a BatchNorm without parameters in
        front of each map's projection: a ViT's maps come out of its LayerNorm, a ConvNeXt's do not, and one channel of its 1/16 stage
        is some 100 times the others. `from_state` reads all three back from the weights."""
        super().__init__()
        c1, c2, c3 = 64 * fine, 32 * fine, 16 * fine
        dims = (dim,) * taps if isinstance(dim, int) else tuple(dim)
        self.input_norms = nn.ModuleList(
            nn.BatchNorm2d(d, affine=False) if normalise else nn.Identity() for d in dims
        )  # no weights in the models without it
        self.projections = nn.ModuleList(nn.Conv2d(d, hidden, 1, bias=False) for d in dims)
        self.fusion_blocks = nn.ModuleList(ConvBlock(hidden, hidden) for _ in dims)  # a block after each tap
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
        decoder = cls(
            dim=dims, hidden=hidden, fine=fine, out=state["head.weight"].shape[0], normalise=normalise
        )  # 4 maps, or 3 in the models that predict contact dams or a depth
        decoder.load_state_dict(state)
        return decoder

    def forward(self, features: Tensor | list[Tensor], size: tuple[int, int], image: Tensor) -> Tensor:
        """`features` (B, taps, 384, g, g) or a list of (B, dim_i, g_i, g_i); `size` the (H, W) of the logits; `image` (B, 3, H, W), normalised."""
        taps = features.unbind(1) if isinstance(features, Tensor) else features
        maps = [projection(norm(tap)) for norm, projection, tap in zip(self.input_norms, self.projections, taps, strict=True)]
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

    def __call__(self, *, pixel_values: Tensor, output_hidden_states: bool) -> Hidden: ...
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


def _pretrained_convnext(name: str) -> ConvNet:
    from transformers import AutoModel

    return AutoModel.from_pretrained(name, dtype=torch.bfloat16)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # transformers does not type the model it builds


def load_convnext(device: torch.device, repo: str) -> ConvNet:
    """The frozen ConvNeXt in bf16 (prediction with the models of v1.0-c). It has no attention, so no attn_implementation (transformers refuses "sdpa" for it)."""
    return _pretrained_convnext(repo).to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode_stages(net: ConvNet, x: Tensor) -> list[Tensor]:
    """Normalised images (B, 3, S, S) -> the maps of the four stages, the deepest first: (B, 1536, S/32, S/32) to (B, 192, S/4, S/4).

    transformers puts the image itself in front of the stages (the last four are the stages whichever version it is). The final
    LayerNorm of the model is not applied: it is on the deepest stage only, and the decoder normalises every map.
    """
    stages = net(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states[-4:]
    return list(reversed(stages))


def normalise(x: Tensor) -> Tensor:
    """Images in [0, 1] -> ImageNet-normalised."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class Networks:
    """The frozen ViT and the decoder, with the compiled versions that the training and validation loops call."""

    def __init__(self, cfg: Config, device: torch.device, vit: Backbone, decoder: Decoder, compiled: bool = True) -> None:
        self.cfg = cfg
        self.device = device
        self.vit = vit
        self.decoder = decoder
        self._encoder: Backbone = torch.compile(vit) if compiled else vit  # pyright: ignore[reportAttributeAccessIssue]  # the compiled module forwards the attributes
        self._decoder = torch.compile(decoder) if compiled else decoder

    @classmethod
    def load(cls, cfg: Config, device: torch.device) -> "Networks":
        """The ViT from the hub and a new decoder. NCHW: channels_last was 20% slower for this decoder, whose convs have 16-64 channels."""
        decoder = Decoder(dim=ENCODER_DIM, hidden=recipe.DECODER_HIDDEN, taps=len(ENCODER_TAPS), fine=recipe.DECODER_FINE)
        return cls(cfg, device, load_vit(device, ENCODER_TAPS, ENCODER), decoder.to(device))

    def logits(self, x: Tensor) -> Tensor:
        """Logits (B, 4, S, S) of a normalised batch (B, 3, S, S), computed in bf16. The ViT sees it resized to cfg.vit_px."""
        cfg = self.cfg
        size = (cfg.img_size, cfg.img_size)
        with torch.autocast(self.device.type, torch.bfloat16):
            xs = x if cfg.vit_px == cfg.img_size else F.interpolate(x, size=(cfg.vit_px, cfg.vit_px), mode="bilinear", align_corners=False)
            features = encode(self._encoder, xs, cfg.grid, ENCODER_TAPS, ENCODER_DIM).to(torch.bfloat16)
            return self._decoder(features, size, x)
