# pyright: reportMissingImports=false, reportAttributeAccessIssue=false, reportIndexIssue=false, reportCallIssue=false, reportOperatorIssue=false, reportOptionalOperand=false, reportArgumentType=false, reportGeneralTypeIssues=false
"""hotv5 (https://github.com/lundaisociety/dinov3-hot): a frozen DINOv3 ViT-L/16 with a UperNet decoder, mask, boundary and distance heads, buildings by a distance watershed.
Runs in the environment of a dinov3-hot checkout (terratorch, lightning, scikit-image, scipy): `cd <dinov3-hot> && PYTHONPATH=<this repo>/src .venv/bin/python -m predictions hotv5 ...`."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Self

import numpy as np

from predictions.model import Instances, Prediction, PredictionModel, register

REPO = "https://github.com/lundaisociety/dinov3-hot"
MASK_THRESHOLD, SEED_MIN_DISTANCE, LARGE_BLOB_PX, H_MAXIMA = 0.5, 4, 1500, 0.2


def instance_separate(mask_prob: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Watershed instances; verbatim from dinov3_hot/infer.py (not imported: that module pulls in torch and terratorch, which the worker processes do not need).
    Blobs up to LARGE_BLOB_PX seed on local maxima of the distance, bigger ones on its h-maxima, so a large roof is one instance."""
    from scipy import ndimage
    from skimage.feature import peak_local_max
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    fg = mask_prob > MASK_THRESHOLD
    if not fg.any():
        return np.zeros_like(fg, dtype=np.uint32)
    components, _ = ndimage.label(fg)
    is_large = np.bincount(components.ravel()) > LARGE_BLOB_PX
    is_large[0] = False
    large_mask = is_large[components]
    small_mask = fg & ~large_mask
    seeds = np.zeros_like(fg, dtype=bool)
    coords = peak_local_max(distance, min_distance=SEED_MIN_DISTANCE, labels=small_mask.astype(np.uint8), exclude_border=False)
    if len(coords):
        seeds[tuple(coords.T)] = True
    if large_mask.any():
        large_distance = distance.astype(np.float32, copy=True)
        large_distance[~large_mask] = float(large_distance[large_mask].min())
        seeds |= h_maxima(large_distance, H_MAXIMA).astype(bool) & large_mask
    markers, n_markers = ndimage.label(seeds)
    if n_markers == 0:
        return ndimage.label(fg)[0].astype(np.uint32)
    return watershed(-distance, markers=markers, mask=fg).astype(np.uint32)


@register
class HotV5(PredictionModel):
    """hotv5 (dinov3-hot): a frozen DINOv3 ViT-L/16 with a UperNet decoder, buildings by a distance watershed."""

    key = "hotv5"
    channels = ("mask", "boundary")  # the distance channel is only used to find the buildings

    def __init__(self, checkout: Path, checkpoint: Path):
        self.checkout, self.checkpoint = checkout.resolve(), (checkout / checkpoint).resolve() if not checkpoint.is_absolute() else checkpoint

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--dinov3-hot", type=Path, default=Path("."), help="the dinov3-hot checkout (default: the current folder)")
        parser.add_argument("--checkpoint", type=Path, default=Path("outputs/hf_ckpt/dinov3l_upernet_hot.ckpt"), help="the checkpoint, relative to the checkout")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(args.dinov3_hot, args.checkpoint)

    def load(self, device: str | None = None) -> None:
        import torch
        import torch.nn.functional as F

        sys.path.insert(0, str(self.checkout / "src"))
        from dinov3_hot.config import load_config, resolve_root
        from dinov3_hot.data import load_norm_stats
        from dinov3_hot.infer import load_model

        pooled = F.adaptive_avg_pool2d

        def pool(x, size):  # mps has no adaptive pooling for these sizes; the pyramid pooling maps are tiny
            return pooled(x.cpu(), size).to(x.device) if x.device.type == "mps" else pooled(x, size)

        F.adaptive_avg_pool2d = pool
        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"))
        cfg = load_config(self.checkout / "conf/train.yaml")
        mean, std = load_norm_stats(cfg.dataset_repo, resolve_root(cfg))
        self.model = load_model(self.checkpoint, cfg, device=str(self.device))
        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: np.ndarray) -> Prediction:
        torch = self._torch
        with torch.inference_mode():
            x = (torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255 - self.mean) / self.std
            logits, _ = self.model(x)
        logits = logits.float().cpu()
        mask, boundary, distance = torch.sigmoid(logits[:, 0]).numpy(), torch.sigmoid(logits[:, 1]).numpy(), torch.tanh(logits[:, 2]).numpy()
        return Prediction({"mask": mask, "boundary": boundary}, np.stack([mask, distance], 1).astype(np.float16))

    def instances(self, work: np.ndarray) -> Instances:
        mask = work[0].astype(np.float32)
        return Instances(instance_separate(mask, work[1].astype(np.float32)).astype(np.int32), mask)

    def provenance(self) -> dict[str, str]:
        sha = hashlib.sha256()
        with self.checkpoint.open("rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                sha.update(block)
        head = subprocess.run(["git", "-C", str(self.checkout), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "unknown"
        post = {"source": "dinov3_hot.infer.instance_separate", "mask_threshold": MASK_THRESHOLD, "seed_min_distance": SEED_MIN_DISTANCE, "large_blob_area_px": LARGE_BLOB_PX, "h_maxima_depth": H_MAXIMA, "checkpoint_sha256": sha.hexdigest()}
        return {"repo": REPO, "revision": head, "description": "DINOv3 ViT-L/16 + UperNet (dinov3-hot v5)", "postprocess": json.dumps(post), "score": "mean mask probability inside the instance"}
