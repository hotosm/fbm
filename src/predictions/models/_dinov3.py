# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""The architecture of the by-dataset models: a frozen DINOv3 ViT-S/16 whose blocks 2, 5, 8 and 11 feed a small trained decoder that predicts three maps at 512 px
(interior seeds, building perimeter, contact dams), with the raw image joining at 1/4 and 1/2 resolution. It does not change between dataset versions, only the weights do.

The same code is in src/training/train_worker.py, which is shipped alone to the machines that train and cannot import this: the two have to stay in step.
Needs torch and transformers, which only the model that uses it imports it with.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

VIT = "facebook/dinov3-vits16-pretrain-lvd1689m"  # gated: the token must have accepted its licence
LAYERS, DIM, REGISTERS, SIZE = (2, 5, 8, 11), 384, 4, 512
GRID = SIZE // 16
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class ConvBlock(nn.Module):
    def __init__(self, i: int, o: int):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o), nn.GELU(), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o))
        self.act, self.shortcut = nn.GELU(), (nn.Conv2d(i, o, 1, bias=False) if i != o else nn.Identity())

    def forward(self, x):
        return self.act(self.block(x) + self.shortcut(x))


class Up(nn.Module):  # bilinear to an explicit size, then a ConvBlock
    def __init__(self, i: int, o: int):
        super().__init__()
        self.conv = ConvBlock(i, o)

    def forward(self, x, size):
        return self.conv(F.interpolate(x, size=size, mode="bilinear", align_corners=False))


class Decoder(nn.Module):
    def __init__(self, dim: int = DIM, h: int = 128, n: int = 4, out: int = 3):
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(dim, h, 1, bias=False) for _ in range(n))
        self.fusion_blocks = nn.ModuleList(ConvBlock(h, h) for _ in range(n))
        self.trunk = nn.Sequential(ConvBlock(h, h), ConvBlock(h, h))
        self.up1, self.up2, self.final_up, self.head = Up(h, 64), Up(64, 32), Up(32, 16), nn.Conv2d(16, out, 1)
        self.stem1 = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.GroupNorm(8, 16), nn.GELU())
        self.stem2 = nn.Sequential(nn.Conv2d(16, 32, 3, 2, 1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
        self.merge1, self.merge2 = ConvBlock(64 + 32, 64), ConvBlock(32 + 16, 32)

    def forward(self, feats, hw, img):  # feats: (B, 4, 384, g, g); img: (B, 3, H, W) normalised
        f = feats.unbind(1)
        y = self.fusion_blocks[0](self.projections[0](f[0]))
        for proj, block, x in zip(self.projections[1:], self.fusion_blocks[1:], f[1:], strict=True):
            y = block(y + proj(x))
        y = self.trunk(y)
        h, w = hw
        y = self.up1(y, (h // 4, w // 4))
        e1 = self.stem1(img)
        y = self.merge1(torch.cat([y, self.stem2(e1)], 1))
        y = self.up2(y, (h // 2, w // 2))
        y = self.merge2(torch.cat([y, e1], 1))
        return self.head(self.final_up(y, (h, w)))


def load_vit(device):
    from transformers import AutoModel

    return AutoModel.from_pretrained(VIT, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode(vit, x):
    """Normalised (B, 3, 512, 512) -> (B, 4, 384, 32, 32): the final LayerNorm on each tapped block, class and register tokens dropped."""
    hidden = vit(pixel_values=x.to(torch.bfloat16), output_hidden_states=True).hidden_states
    return torch.stack([vit.norm(hidden[i + 1])[:, 1 + REGISTERS :].reshape(len(x), GRID, GRID, DIM).permute(0, 3, 1, 2) for i in LAYERS], 1)
