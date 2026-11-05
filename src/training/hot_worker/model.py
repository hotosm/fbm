"""The frozen DINOv3 encoder, the decoder that is trained on its features, and the compiled forward pass.

The names of the decoder's parts are the keys of the checkpoints on the hub, so they must not change.
"""

from collections.abc import Sequence
from typing import Protocol, Self

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import recipe
from .config import DIM, TAPS, Config
from .config import VIT as VIT  # noqa: PLC0414  (re-exported: the prediction code reads it from here)

MEAN, STD = (
    (0.485, 0.456, 0.406),
    (0.229, 0.224, 0.225),
)  # ImageNet, which the ViT was trained with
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


class Decoder(nn.Module):
    """The four feature maps of the ViT (B, 4, DIM, g, g) -> logits (B, 4, H, W).

    The ViT only sees 16 px patches, so the raw image joins at 1/4 and 1/2 of the output size. The output is the native
    tile resolution: a skip at full size would add nothing.
    """

    def __init__(
        self,
        dim: int | tuple[int, ...] = DIM,
        hidden: int = recipe.DECODER_HIDDEN,
        taps: int = len(TAPS),
        out: int = OUTPUTS,
        fine: int = recipe.DECODER_FINE,
    ) -> None:
        """`fine` multiplies the channels of the stages at 1/4, 1/2 and full size: 2 since v0.4-lr-wide (2.93M parameters), 1 in
        the models before it (2.25M), which the prediction code still loads. `hidden` is the width of the trunk that fuses the
        ViT's layers: 128 in every published model except two experiment runs. `from_state` reads both back from the weights."""
        super().__init__()
        c1, c2, c3 = 64 * fine, 32 * fine, 16 * fine
        dims = (dim,) * taps if isinstance(dim, int) else tuple(dim)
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
        """A decoder of the widths of `state` (each tap's channels, the trunk's, and `fine`), with the weights loaded."""
        dims = tuple(state[f"projections.{i}.weight"].shape[1] for i in range(sum(k.startswith("projections.") for k in state)))
        hidden = state["projections.0.weight"].shape[0]
        fine = state["stem1.0.weight"].shape[0] // 16  # c3 = 16 * fine
        decoder = cls(dim=dims, hidden=hidden, fine=fine, out=state["head.weight"].shape[0])  # 4 maps, or 3 in the models that predict contact dams or a depth
        decoder.load_state_dict(state)
        return decoder

    def forward(self, features: Tensor | list[Tensor], size: tuple[int, int], image: Tensor) -> Tensor:
        """`features` (B, taps, DIM, g, g) or a list of (B, dim_i, g, g); `size` the (H, W) of the logits; `image` (B, 3, H, W), normalised."""
        taps = features.unbind(1) if isinstance(features, Tensor) else features
        y = self.fusion_blocks[0](self.projections[0](taps[0]))
        for projection, block, tap in zip(self.projections[1:], self.fusion_blocks[1:], taps[1:], strict=True):
            y = block(y + projection(tap))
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


class Backbone(Protocol):
    """The parts of the transformers DINOv3 ViT that are used; transformers does not type them."""

    model: Layers

    def __call__(self, *, pixel_values: Tensor, output_hidden_states: bool) -> Hidden: ...
    def norm(self, hidden: Tensor) -> Tensor: ...
    def embeddings(self, x: Tensor) -> Tensor: ...
    def rope_embeddings(self, x: Tensor) -> tuple[Tensor, Tensor]: ...
    def to(self, device: torch.device) -> Self: ...
    def eval(self) -> Self: ...
    def requires_grad_(self, requires_grad: bool = True) -> Self: ...


def _pretrained(name: str, attn_implementation: str | None) -> Backbone:
    from transformers import AutoModel

    extra = {} if attn_implementation is None else {"attn_implementation": attn_implementation}
    return AutoModel.from_pretrained(name, dtype=torch.bfloat16, **extra)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # transformers does not type the model it builds


def load_vit(device: torch.device, taps: tuple[int, ...] | None = None, repo: str = VIT) -> Backbone:
    """The frozen backbone in bf16 (the ViT-L/16 unless `repo` names another); with `taps` it keeps only the blocks up to the last of them (a truncated ViT runs fewer blocks)."""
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


def normalise(x: Tensor) -> Tensor:
    """Images in [0, 1] -> ImageNet-normalised."""
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


class Networks:
    """The frozen encoder and the decoder, with the compiled versions that the training and validation loops call."""

    def __init__(self, cfg: Config, device: torch.device, vit: Backbone, decoder: Decoder, compiled: bool = True) -> None:
        self.cfg = cfg
        self.device = device
        self.vit = vit
        self.decoder = decoder
        self._encoder: Backbone = torch.compile(vit) if compiled else vit  # pyright: ignore[reportAttributeAccessIssue]  # the compiled module forwards the attributes
        self._decoder = torch.compile(decoder) if compiled else decoder

    @classmethod
    def load(cls, cfg: Config, device: torch.device) -> "Networks":
        """The backbone from the hub and a new decoder. NCHW: channels_last was 20% slower for this decoder, whose convs have 16-64 channels."""
        decoder = Decoder(dim=DIM, hidden=recipe.DECODER_HIDDEN, taps=len(TAPS), fine=recipe.DECODER_FINE)
        return cls(cfg, device, load_vit(device, TAPS), decoder.to(device))

    def logits(self, x: Tensor) -> Tensor:
        """Logits (B, 4, S, S) of a normalised batch (B, 3, S, S), computed in bf16. The backbone sees it resized to cfg.vit_px."""
        cfg = self.cfg
        size = (cfg.img_size, cfg.img_size)
        with torch.autocast(self.device.type, torch.bfloat16):
            xs = x if cfg.vit_px == cfg.img_size else F.interpolate(x, size=(cfg.vit_px, cfg.vit_px), mode="bilinear", align_corners=False)
            features = encode(self._encoder, xs, cfg.grid).to(torch.bfloat16)
            return self._decoder(features, size, x)
