"""Export LundAISociety/dinov3-building-segmenter-v1 to ONNX for the pipeline, and check the export against PyTorch.

The hub repo holds only the decoder weights (`dinov3_decoder_best.pt`); the backbone is the frozen DINOv3 ViT-S/16 of
`facebook/dinov3-vits16-pretrain-lvd1689m`. The model is rebuilt as in dinov3-hot's `scripts/asym_infer.py`, which is what
the checkpoint was verified against: the ViT's final LayerNorm is applied to each of the four tapped blocks, the decoder's
norms use min(32, channels) groups, and a 256 px tile goes through the backbone at 2x (512 px, a 32 x 32 token grid).

Needs torch, transformers, onnx and onnxscript, which the pipeline itself does not (it runs the result with onnxruntime):
    <python with those>  scripts/export_onnx.py OUT_DIR [--revision SHA]

Writes OUT_DIR/dinov3_building_segmenter.onnx (and .onnx.data when the weights are stored beside the graph), prints their
sha256 for the pins in src/inference/model.py, then compares the ONNX with PyTorch on random tiles.

Input `image` [8, 3, 256, 256] float32, normalised with the ImageNet mean and std (a static batch of 8, which the
pipeline pads to); output `logits` [8, 3, 256, 256]: interior seeds, building perimeter, contact dams. Apply a sigmoid.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModel

REPO = "LundAISociety/dinov3-building-segmenter-v1"
BACKBONE = "facebook/dinov3-vits16-pretrain-lvd1689m"
BATCH, SIZE = 8, 256
NAME = "dinov3_building_segmenter.onnx"


class Unit(nn.Module):  # relu(x + conv-norm-relu-conv-norm(x)); the keys (block.0..4) are the checkpoint's
    def __init__(self, c: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(min(32, c), c), nn.ReLU(),
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.GroupNorm(min(32, c), c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.block(x))


class Up(nn.Module):  # x2 bilinear, then a conv block with a 1x1 shortcut
    def __init__(self, i: int, o: int):
        super().__init__()
        self.conv = nn.Module()
        self.conv.block = nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o), nn.ReLU(),
            nn.Conv2d(o, o, 3, padding=1, bias=False), nn.GroupNorm(min(32, o), o),
        )
        self.conv.shortcut = nn.Conv2d(i, o, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return F.relu(self.conv.block(x) + self.conv.shortcut(x))


class Segmenter(nn.Module):
    def __init__(self, revision: str | None):
        super().__init__()
        self.vit = AutoModel.from_pretrained(BACKBONE).eval()
        self.projections = nn.ModuleList(nn.Conv2d(384, 128, 1, bias=False) for _ in range(4))
        self.fusion_blocks, self.trunk = nn.ModuleList(Unit(128) for _ in range(4)), nn.ModuleList(Unit(128) for _ in range(2))
        self.up1, self.up2, self.final_up, self.head = Up(128, 64), Up(64, 32), Up(32, 16), nn.Conv2d(16, 3, 1)
        state = torch.load(hf_hub_download(REPO, "dinov3_decoder_best.pt", revision=revision), map_location="cpu")
        missing = self.load_state_dict(state, strict=False)
        assert not missing.unexpected_keys and all(k.startswith("vit.") for k in missing.missing_keys), missing

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 3, 256, 256) normalised -> (B, 3, 256, 256) logits
        g = x.shape[-1] * 2 // 16
        hs = self.vit(pixel_values=F.interpolate(x, scale_factor=2, mode="bilinear"), output_hidden_states=True).hidden_states
        # tap blocks 3, 6, 9 and 12, apply the ViT's final norm, and drop the class token and the 4 registers
        f = [self.vit.norm(hs[i + 1])[:, 5:].reshape(len(x), g, g, 384).permute(0, 3, 1, 2).contiguous() for i in (2, 5, 8, 11)]
        y = sum(b(p(v)) for b, p, v in zip(self.fusion_blocks, self.projections, f, strict=True))
        for b in self.trunk:
            y = b(y)
        return self.head(self.final_up(self.up2(self.up1(y))))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--revision", default=None, help="revision of the hub repo whose decoder weights to export")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / NAME

    model = Segmenter(args.revision).eval()
    x = torch.randn(BATCH, 3, SIZE, SIZE)
    torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["logits"], dynamo=True, external_data=True)
    files = sorted(args.out.glob(NAME + "*"))
    for f in files:
        print(f"{sha256(f)}  {f.name}  ({f.stat().st_size / 1e6:.0f} MB)")

    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        expected = model(x).numpy()
    got = session.run(None, {"image": x.numpy()})[0]
    diff = np.abs(expected - got)
    print(f"onnx vs torch on random tiles: logits max abs diff {diff.max():.2e}, mean {diff.mean():.2e}")


if __name__ == "__main__":
    main()
