"""DINOv3 ViT-S patch vectors of a tile: the tile scaled to 512 px gives 32 x 32 patches, each covering 8 x 8 px of the 256 px tile.

The tile's mean vector is removed and what is left is scaled to unit length. The mean carries what the whole tile looks like (a pool
somewhere in view makes every patch look a little like a pool), which is why it is taken out; cosine similarity and the linear probes of
`search` then compare what is particular to a patch.
"""

import cv2
import numpy as np
import torch
from transformers import AutoModel

from vector_search.constants import GRID, INPUT, MODEL

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


class Encoder:
    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(MODEL).eval().to(self.device)

    @torch.no_grad()
    def __call__(self, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """(B, GRID * GRID, DIM) float16 unit vectors, row-major over (patch row, patch column), and the (B, DIM) tile means.
        `images` are RGB uint8 tiles."""
        x = np.stack(
            [(cv2.resize(i, (INPUT, INPUT), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255 - _MEAN) / _STD for i in images]
        )
        t = torch.from_numpy(x).permute(0, 3, 1, 2).to(self.device)
        tokens = self.model(pixel_values=t).last_hidden_state[:, -GRID * GRID :].float()  # drop the class and register tokens
        mean = tokens.mean(dim=1, keepdim=True)
        v = tokens - mean
        v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return v.half().cpu().numpy(), mean[:, 0].half().cpu().numpy()
