"""The frozen DINOv3 encoder, the decoder that is trained on its features, and the compiled forward pass.

The names of the decoder's parts are the keys of the checkpoints on the hub, so they must not change.
"""

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import DIM, ENCODERS, TAPS, VIT, Config  # noqa: F401  (VIT: the prediction code reads it from here)

MEAN, STD = (
    (0.485, 0.456, 0.406),
    (0.229, 0.224, 0.225),
)  # ImageNet, which the ViT was trained with
REGISTERS = 4  # tokens after the class token that are no patches
OUTPUTS = 4  # maps the decoder predicts: interior, border, and the x and y of the vector


class ConvBlock(nn.Module):
    def __init__(self, inp: int, out: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(inp, out, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, out), out),
            nn.GELU(),
            nn.Conv2d(out, out, 3, padding=1, bias=False),
            nn.GroupNorm(min(32, out), out),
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
    """The four feature maps of the ViT (B, 4, 384, g, g) -> logits (B, 4, H, W).

    The ViT only sees 16 px patches, so the raw image joins at 1/4 and 1/2 of the output size. 1/2 is the native tile
    resolution: a skip at full size would add nothing.
    """

    def __init__(
        self,
        dim: int = DIM,
        hidden: int = 128,
        taps: int = len(TAPS),
        out: int = OUTPUTS,
        fine: int = 2,
    ) -> None:
        """`fine` multiplies the channels of the stages at 1/4, 1/2 and full size: 2 since v0.4-lr-wide (2.93M parameters), 1 in
        the models before it (2.25M), which the prediction code still loads. `hidden` is the width of the trunk that fuses the
        ViT's layers: 128 in every published model. `from_state` reads both back from the weights."""
        super().__init__()
        c1, c2, c3 = 64 * fine, 32 * fine, 16 * fine
        self.projections = nn.ModuleList(nn.Conv2d(dim, hidden, 1, bias=False) for _ in range(taps))
        self.fusion_blocks = nn.ModuleList(ConvBlock(hidden, hidden) for _ in range(taps))
        self.trunk = nn.Sequential(ConvBlock(hidden, hidden), ConvBlock(hidden, hidden))
        self.up1 = Up(hidden, c1)
        self.up2 = Up(c1, c2)
        self.final_up = Up(c2, c3)
        self.head = nn.Conv2d(c3, out, 1)
        self.stem1 = nn.Sequential(nn.Conv2d(3, c3, 3, 2, 1, bias=False), nn.GroupNorm(8, c3), nn.GELU())
        self.stem2 = nn.Sequential(nn.Conv2d(c3, c2, 3, 2, 1, bias=False), nn.GroupNorm(8, c2), nn.GELU())
        self.merge1 = ConvBlock(c1 + c2, c1)
        self.merge2 = ConvBlock(c2 + c3, c2)

    @classmethod
    def from_state(cls, state: dict[str, Tensor]) -> "Decoder":
        """A decoder of the widths of `state` (the ViT's channels, the trunk's, and `fine`), with the weights loaded."""
        projection = state["projections.0.weight"]
        decoder = cls(dim=projection.shape[1], hidden=projection.shape[0], fine=state["up1.conv.block.0.weight"].shape[0] // 64)
        decoder.load_state_dict(state)
        return decoder

    def forward(self, features: Tensor, size: tuple[int, int], image: Tensor) -> Tensor:
        """`features` (B, 4, 384, g, g); `size` the (H, W) of the logits; `image` (B, 3, H, W), normalised."""
        taps = features.unbind(1)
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


def load_vit(device: torch.device, encoder: str = "vits16") -> Any:
    """The frozen ViT in bf16. Typed as Any: the transformers model has no useful type for `.norm` and the call."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(ENCODERS[encoder][0], dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode(vit: Any, x: Tensor, grid: int, taps: tuple[int, ...] = TAPS, dim: int = DIM) -> Tensor:
    """Normalised images (B, 3, S, S) -> (B, 4, dim, grid, grid).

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

    def __init__(self, cfg: Config, device: torch.device, vit: Any, decoder: Decoder, compiled: bool = True) -> None:
        self.cfg = cfg
        self.device = device
        self.vit = vit
        self.decoder = decoder
        self._encoder = torch.compile(vit) if compiled else vit
        self._decoder = torch.compile(decoder) if compiled else decoder

    @classmethod
    def load(cls, cfg: Config, device: torch.device) -> "Networks":
        """The ViT from the hub and a new decoder. NCHW: channels_last was 20% slower for this decoder, whose convs have 16-64 channels."""
        _, _, dim = ENCODERS[cfg.encoder]
        return cls(cfg, device, load_vit(device, cfg.encoder), Decoder(dim=dim, hidden=cfg.decoder_hidden, fine=cfg.decoder_fine).to(device))

    def logits(self, x: Tensor) -> Tensor:
        """Logits (B, 4, S, S) of a normalised batch (B, 3, S, S), computed in bf16."""
        size = (self.cfg.img_size, self.cfg.img_size)
        with torch.autocast(self.device.type, torch.bfloat16):
            _, taps, dim = ENCODERS[self.cfg.encoder]
            return self._decoder(encode(self._encoder, x, self.cfg.grid, taps, dim).to(torch.bfloat16), size, x)
