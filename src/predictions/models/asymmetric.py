# pyright: reportMissingImports=false, reportAttributeAccessIssue=false
"""The asymmetric-loss model (LundAISociety/dinov3-asymmetric-building-segmenter): a frozen DINOv3 ViT-S/16 and a decoder trained with the relaxed asymmetric loss, at 256 px."""

import json
from pathlib import Path

import numpy as np

import inference.postprocess as postprocess
from inference.model import MODEL_REVISION
from predictions.model import Instances, Prediction, PredictionModel, register
from predictions.models._common import fetch, git_commit
from predictions.models.by_dataset import _THRESHOLDS

REPO = "LundAISociety/dinov3-asymmetric-building-segmenter"  # the same repo as the pipeline's model, pinned by inference.model.MODEL_REVISION


@register
class Asymmetric(PredictionModel):
    """The asymmetric-loss model: a frozen DINOv3 ViT-S/16 and a decoder trained with the relaxed asymmetric loss, at 256 px."""

    key = "asymmetric"
    channels = ("mask", "boundary", "contact")  # mask is the interior seeds

    def load(self, device: str | None = None) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from transformers import AutoModel

        class Unit(nn.Module):  # relu(x + conv-norm-relu-conv-norm(x)); the keys (block.0..4) are the checkpoint's
            def __init__(self, c):
                super().__init__()
                self.block = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(min(32, c), c), nn.ReLU(), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(min(32, c), c))

            def forward(self, x):
                return F.relu(x + self.block(x))

        class Up(nn.Module):  # x2 bilinear, then a conv block with a 1x1 shortcut
            def __init__(self, i, o):
                super().__init__()
                self.conv = nn.Module()
                self.conv.block = nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o), nn.ReLU(), nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o))
                self.conv.shortcut = nn.Conv2d(i, o, 1, bias=False)

            def forward(self, x):
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
                return F.relu(self.conv.block(x) + self.conv.shortcut(x))

        class Segmenter(nn.Module):
            def __init__(self):
                super().__init__()
                self.vit = AutoModel.from_pretrained("facebook/dinov3-vits16-pretrain-lvd1689m").eval()
                self.projections = nn.ModuleList(nn.Conv2d(384, 128, 1, bias=False) for _ in range(4))
                self.fusion_blocks, self.trunk = nn.ModuleList(Unit(128) for _ in range(4)), nn.ModuleList(Unit(128) for _ in range(2))
                self.up1, self.up2, self.final_up, self.head = Up(128, 64), Up(64, 32), Up(32, 16), nn.Conv2d(16, 3, 1)

            def forward(self, x):  # (B, 3, 256, 256) normalised -> (B, 3, 256, 256) logits; the tile goes through the encoder at 512 px, a 32x32 token grid
                g = x.shape[-1] * 2 // 16
                hidden = self.vit(pixel_values=F.interpolate(x, scale_factor=2, mode="bilinear"), output_hidden_states=True).hidden_states
                f = [self.vit.norm(hidden[i + 1])[:, 5:].reshape(len(x), g, g, 384).permute(0, 3, 1, 2).contiguous() for i in (2, 5, 8, 11)]
                y = sum(b(p(v)) for b, p, v in zip(self.fusion_blocks, self.projections, f, strict=True))
                for b in self.trunk:
                    y = b(y)
                return self.head(self.final_up(self.up2(self.up1(y))))

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        self.weights = fetch(f"hub:{REPO}/dinov3_decoder_best.pt@{MODEL_REVISION}")
        self.net = Segmenter()
        missing = self.net.load_state_dict(torch.load(self.weights.path, map_location="cpu"), strict=False)  # the encoder comes from the hub, the file has the decoder
        assert not missing.unexpected_keys and all(k.startswith("vit.") for k in missing.missing_keys)
        self.net.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: np.ndarray) -> Prediction:
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255
            p = torch.sigmoid(self.net((x - self.mean) / self.std).float()).cpu().numpy()
        return Prediction({c: p[:, i] for i, c in enumerate(self.channels)}, np.rint(p * 255).astype(np.uint8))

    def instances(self, work: np.ndarray) -> Instances:
        p = work.astype(np.float32) / 255
        return Instances(postprocess.instance_map(p[0], p[1], p[2]), p[0])

    def provenance(self) -> dict[str, str]:
        return {
            "repo": REPO,
            "revision": MODEL_REVISION,
            "description": "DINOv3 ViT-S/16 + decoder trained with the relaxed asymmetric loss",
            "postprocess": json.dumps({"file": "src/inference/postprocess.py", "commit": git_commit(Path(postprocess.__file__)), "repo": "lundaisociety/dataset-hot", "thresholds": {k: getattr(postprocess, k) for k in _THRESHOLDS}}),
            "score": "mean interior probability inside the instance",
        }
