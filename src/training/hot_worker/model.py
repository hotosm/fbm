"""The frozen DINOv3 encoder, the decoder that is trained on its features, and the compiled forward pass.

The names of the decoder's parts are the keys of the checkpoints on the hub, so they must not change.
"""

from collections.abc import Sequence
from typing import Protocol, Self, TypedDict, Unpack

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from .config import DIM, ENCODERS, TAPS, Config, DecoderConfig, decoder_kwargs
from .config import VIT as VIT  # noqa: PLC0414  (re-exported: the prediction code reads it from here)

MEAN, STD = (
    (0.485, 0.456, 0.406),
    (0.229, 0.224, 0.225),
)  # ImageNet, which the ViT was trained with
REGISTERS = 4  # tokens after the class token that are no patches
OUTPUTS = 4  # maps the decoder predicts: interior, border, and the x and y of the vector


def _norm(kind: str, c: int, groups: int = 32) -> nn.Module:
    return nn.GroupNorm(min(groups, c), c) if kind == "gn" else nn.BatchNorm2d(c)


def _act(kind: str) -> nn.Module:
    return nn.GELU() if kind == "gelu" else nn.ReLU(inplace=True)


def _conv3(inp: int, out: int, conv: str) -> nn.Module:
    if conv == "dw":  # depthwise-separable
        return nn.Sequential(nn.Conv2d(inp, inp, 3, padding=1, groups=inp, bias=False), nn.Conv2d(inp, out, 1, bias=False))
    return nn.Conv2d(inp, out, 3, padding=1, bias=False)


class BlockKw(TypedDict, total=False):
    """The knobs of a ConvBlock besides its widths."""

    conv: str
    norm: str
    act: str
    convs: int


class ConvBlock(nn.Module):
    """With the defaults the layers (and so the checkpoint keys block.0 .. block.4) of every published model."""

    def __init__(self, inp: int, out: int, conv: str = "full", norm: str = "gn", act: str = "gelu", convs: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = [_conv3(inp, out, conv), _norm(norm, out)]
        for _ in range(convs - 1):
            layers += [_act(act), _conv3(out, out, conv), _norm(norm, out)]
        self.block = nn.Sequential(*layers)
        self.act = _act(act)
        self.shortcut = nn.Conv2d(inp, out, 1, bias=False) if inp != out else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.block(x) + self.shortcut(x))


class Up(nn.Module):
    """Bilinear resize to an explicit size, then a ConvBlock."""

    def __init__(self, inp: int, out: int, **kw: Unpack[BlockKw]) -> None:
        super().__init__()
        self.conv = ConvBlock(inp, out, **kw)

    def forward(self, x: Tensor, size: tuple[int, int]) -> Tensor:
        return self.conv(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


class Decoder(nn.Module):
    """The four feature maps of the ViT (B, 4, 384, g, g) -> logits (B, 4, H, W).

    The ViT only sees 16 px patches, so the raw image joins at 1/4 and 1/2 of the output size. 1/2 is the native tile
    resolution: a skip at full size would add nothing.
    """

    def __init__(
        self,
        dim: int | tuple[int, ...] = DIM,
        hidden: int = 128,
        taps: int = len(TAPS),
        out: int = OUTPUTS,
        fine: int = 2,
        trunk: int = 2,
        fusion: str = "blocks",
        conv: str = "full",
        norm: str = "gn",
        act: str = "gelu",
        convs: int = 2,
        out_scale: str = "full",
    ) -> None:
        """`fine` multiplies the channels of the stages at 1/4, 1/2 and full size: 2 since v0.4-lr-wide (2.93M parameters), 1 in
        the models before it (2.25M), which the prediction code still loads. `hidden` is the width of the trunk that fuses the
        ViT's layers: 128 in every published model. `from_state` reads both back from the weights."""
        super().__init__()
        c1, c2, c3 = 64 * fine, 32 * fine, 16 * fine
        dims = (dim,) * taps if isinstance(dim, int) else tuple(dim)
        kw: BlockKw = {"conv": conv, "norm": norm, "act": act, "convs": convs}
        self.fusion, self.out_scale = fusion, out_scale
        self.projections = nn.ModuleList(nn.Conv2d(d, hidden, 1, bias=False) for d in dims)
        self.fusion_blocks = nn.ModuleList(ConvBlock(hidden, hidden, **kw) for _ in range(len(dims) if fusion == "blocks" else 1))
        self.trunk = nn.Sequential(*(ConvBlock(hidden, hidden, **kw) for _ in range(trunk)))
        self.up1 = Up(hidden, c1, **kw)
        self.up2 = Up(c1, c2, **kw)
        if out_scale == "full":
            self.final_up = Up(c2, c3, **kw)
        self.head = nn.Conv2d(c3 if out_scale == "full" else c2, out, 1)
        self.stem1 = nn.Sequential(nn.Conv2d(3, c3, 3, 2, 1, bias=False), _norm(norm, c3, 8), _act(act))
        self.stem2 = nn.Sequential(nn.Conv2d(c3, c2, 3, 2, 1, bias=False), _norm(norm, c2, 8), _act(act))
        self.merge1 = ConvBlock(c1 + c2, c1, **kw)
        self.merge2 = ConvBlock(c2 + c3, c2, **kw)

    @classmethod
    def from_state(cls, state: dict[str, Tensor], config: DecoderConfig | None = None) -> "Decoder":
        """A decoder of the widths of `state` (each tap's channels, the trunk's, and `fine`) and the knobs of the run's `config`
        (its config.json; none or an old one = the published architecture), with the weights loaded."""
        dims = tuple(state[f"projections.{i}.weight"].shape[1] for i in range(sum(k.startswith("projections.") for k in state)))
        hidden = state["projections.0.weight"].shape[0]
        fine = state["stem1.0.weight"].shape[0] // 16  # c3 = 16 * fine, whatever the convs of the blocks are
        decoder = cls(dim=dims, hidden=hidden, fine=fine, **decoder_kwargs(config or {}))
        decoder.load_state_dict(state)
        return decoder

    def forward(self, features: Tensor | list[Tensor], size: tuple[int, int], image: Tensor) -> Tensor:
        """`features` (B, taps, 384, g, g) or a list of (B, dim_i, g, g); `size` the (H, W) of the logits; `image` (B, 3, H, W), normalised."""
        taps = features.unbind(1) if isinstance(features, Tensor) else features
        if self.fusion == "blocks":
            y = self.fusion_blocks[0](self.projections[0](taps[0]))
            for projection, block, tap in zip(self.projections[1:], self.fusion_blocks[1:], taps[1:], strict=True):
                y = block(y + projection(tap))
        else:  # the projections summed (= one 1x1 conv on the concatenated taps), then one block
            y = sum((p(t) for p, t in zip(self.projections, taps, strict=True)), start=torch.zeros((), device=image.device))
            y = self.fusion_blocks[0](y)
        y = self.trunk(y)
        height, width = size
        y = self.up1(y, (height // 4, width // 4))
        half = self.stem1(image)
        y = self.merge1(torch.cat([y, self.stem2(half)], 1))
        y = self.up2(y, (height // 2, width // 2))
        y = self.merge2(torch.cat([y, half], 1))
        if self.out_scale == "full":
            return self.head(self.final_up(y, (height, width)))
        return F.interpolate(self.head(y), size=size, mode="bilinear", align_corners=False)  # the loss and the watershed still see full-size maps

    def fold_norms(self) -> "Decoder":
        """Each BatchNorm folded into the conv before it, for inference (decoder_norm bn; a no-op for GroupNorm). Call after .eval()."""
        for seq in [m for m in self.modules() if isinstance(m, nn.Sequential)]:
            for i in range(1, len(seq)):
                norm = seq[i]
                if isinstance(norm, nn.BatchNorm2d):
                    prev = seq[i - 1]
                    conv = prev[-1] if isinstance(prev, nn.Sequential) else prev  # dw: the pointwise conv
                    if isinstance(conv, nn.Conv2d):
                        fused = fuse_conv_bn_eval(conv, norm)
                        conv.weight, conv.bias = fused.weight, fused.bias
                        seq[i] = nn.Identity()
        return self


class Layer(Protocol):
    def __call__(self, hidden: Tensor, *, position_embeddings: tuple[Tensor, Tensor]) -> Tensor: ...


class Layers(Protocol):
    layer: Sequence[Layer]


class Hidden(Protocol):
    hidden_states: tuple[Tensor, ...]


class Backbone(Protocol):
    """The parts of the transformers DINOv3 model (ViT or ConvNeXt) that are used; transformers does not type them."""

    model: Layers  # a ViT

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


def load_vit(device: torch.device, encoder: str = "vits16", taps: tuple[int, ...] | None = None) -> Backbone:
    """The frozen backbone in bf16; a ViT keeps only the blocks up to the last of `taps` (a truncated ViT runs fewer blocks)."""
    name = ENCODERS[encoder][0]
    model = _pretrained(name, None if encoder.startswith("convnext") else "sdpa")
    if taps is not None and not encoder.startswith("convnext"):
        model.model.layer = model.model.layer[: max(taps) + 1]
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode(vit: Backbone, x: Tensor, grid: int, taps: tuple[int, ...] = TAPS, dim: int | tuple[int, ...] = DIM, token_pool: int = -1) -> Tensor | list[Tensor]:
    """Normalised images (B, 3, S, S) -> (B, taps, dim, grid, grid); a ConvNeXt -> a list of (B, dim_i, grid, grid).

    The final LayerNorm is applied to each tapped block and the class and register tokens are dropped, which is what the
    shipped checkpoint was trained on. `token_pool` >= 0: the patch tokens are 2x2 average-pooled after that block (the later
    taps upsampled back to the grid).
    """
    if not isinstance(dim, int):  # a ConvNeXt: its stages at strides 4..32, brought to the stride-16 grid
        stages = vit(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states[-4:]
        out: list[Tensor] = []
        for s in taps:
            m = stages[s]
            m = F.adaptive_avg_pool2d(m, grid) if m.shape[-1] > grid else F.interpolate(m, size=(grid, grid), mode="bilinear", align_corners=False) if m.shape[-1] < grid else m
            out.append(m)
        return out
    if token_pool < 0:
        hidden = vit(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states
        maps = [vit.norm(hidden[tap + 1])[:, 1 + REGISTERS :].reshape(len(x), grid, grid, dim).permute(0, 3, 1, 2) for tap in taps]
        return torch.stack(maps, 1)
    x = x.to(torch.bfloat16)
    maps: list[Tensor] = []
    h, rope, g = vit.embeddings(x), vit.rope_embeddings(x), grid
    for i, layer in enumerate(vit.model.layer):
        h = layer(h, position_embeddings=rope)
        if i in taps:
            m = vit.norm(h)[:, 1 + REGISTERS :].reshape(len(x), g, g, dim).permute(0, 3, 1, 2)
            maps.append(m if g == grid else F.interpolate(m, size=(grid, grid), mode="bilinear", align_corners=False))
        if i == token_pool:
            patches = F.avg_pool2d(h[:, 1 + REGISTERS :].reshape(len(x), g, g, dim).permute(0, 3, 1, 2), 2)
            g //= 2
            h = torch.cat([h[:, : 1 + REGISTERS], patches.flatten(2).transpose(1, 2)], 1)
            rope = vit.rope_embeddings(x[:, :, : g * 16, : g * 16])  # the RoPE of the coarser grid (it only reads the shape)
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
        _, _, dim = ENCODERS[cfg.encoder]
        taps = cfg.tap_blocks
        dims = tuple(dim[t] for t in taps) if not isinstance(dim, int) else dim
        decoder = Decoder(dim=dims, hidden=cfg.decoder_hidden, taps=len(taps), fine=cfg.decoder_fine, **cfg.decoder_kwargs())
        return cls(cfg, device, load_vit(device, cfg.encoder, taps), decoder.to(device))

    def logits(self, x: Tensor) -> Tensor:
        """Logits (B, 4, S, S) of a normalised batch (B, 3, S, S), computed in bf16. The backbone sees it resized to cfg.vit_px."""
        cfg = self.cfg
        size = (cfg.img_size, cfg.img_size)
        with torch.autocast(self.device.type, torch.bfloat16):
            _, _, dim = ENCODERS[cfg.encoder]
            xs = x if cfg.vit_px == cfg.img_size else F.interpolate(x, size=(cfg.vit_px, cfg.vit_px), mode="bilinear", align_corners=False)
            features = encode(self._encoder, xs, cfg.grid, cfg.tap_blocks, dim, cfg.token_pool)
            features = features.to(torch.bfloat16) if isinstance(features, Tensor) else [f.to(torch.bfloat16) for f in features]
            return self._decoder(features, size, x)
