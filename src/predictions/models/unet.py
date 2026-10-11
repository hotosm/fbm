# pyright: reportMissingImports=false, reportAttributeAccessIssue=false, reportIndexIssue=false, reportCallIssue=false, reportOperatorIssue=false, reportOptionalOperand=false, reportArgumentType=false, reportGeneralTypeIssues=false
"""A segmentation_models_pytorch U-Net with three heads (mask, distance, boundary), like nilsho01/unet-effb4-dist3-buildings. Needs segmentation-models-pytorch==0.3.4, efficientnet-pytorch, timm,
pretrainedmodels, scipy and scikit-image (`uv run --with ...`)."""

import argparse
import json
from typing import Self

import numpy as np
from huggingface_hub import HfApi, hf_hub_download

from predictions.model import Instances, Prediction, PredictionModel, register

DEFAULT_REPO = "nilsho01/unet-effb4-dist3-buildings"


@register
class UNet(PredictionModel):
    """A U-Net with an EfficientNet encoder and three heads (mask, distance, boundary), by default nilsho01/unet-effb4-dist3-buildings."""

    key = "unet"
    channels = ("mask", "boundary")  # the distance channel is only used to find the buildings

    def __init__(self, repo: str, revision: str | None):
        self.repo = repo
        self.revision = HfApi().model_info(repo, revision=revision).sha or "main"
        with open(hf_hub_download(repo, "best_threshold.json", revision=self.revision)) as f:
            self.threshold: float = json.load(f)["threshold"]  # the mask threshold the model was selected at

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--repo", default=DEFAULT_REPO, help=f"hub repo with best.pth and best_threshold.json (default {DEFAULT_REPO})")
        parser.add_argument("--revision", help="commit or branch of the repo (default: its latest)")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(args.repo, args.revision)

    def load(self, device: str | None = None) -> None:
        import segmentation_models_pytorch as smp
        import torch

        self._torch = torch
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
        net = smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=3)
        state = torch.load(hf_hub_download(self.repo, "best.pth", revision=self.revision), map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"] if "model" in state else state)  # the file is a plain state dict, though the model card says otherwise
        self.net = net.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: np.ndarray) -> Prediction:
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255
            p = torch.sigmoid(self.net((x - self.mean) / self.std)).float().cpu().numpy()  # channels: mask, distance, boundary
        return Prediction({"mask": p[:, 0], "boundary": p[:, 2]}, p[:, :2].astype(np.float16))

    def instances(self, work: np.ndarray) -> Instances:
        import scipy.ndimage as ndi
        from skimage.segmentation import watershed

        mask, edt = work[0].astype(np.float32), work[1].astype(np.float32)
        fg = mask > self.threshold
        if not fg.any():
            return Instances(np.zeros(fg.shape, np.int32), mask)
        seeds = ndi.label((edt > 0.5) & fg)[0]
        labels = watershed(-ndi.distance_transform_edt(fg), markers=seeds, mask=fg)  # fg regions without a seed stay background, as in the model card
        return Instances(labels.astype(np.int32), mask)

    def provenance(self) -> dict[str, str]:
        post = {"source": f"README of {self.repo}", "threshold": self.threshold, "seeds": "label((edt > 0.5) & mask)", "watershed": "on -distance_transform_edt(mask), within the mask; mask regions without a seed are dropped"}
        return {"repo": self.repo, "revision": self.revision, "description": "U-Net with an EfficientNet encoder and three heads", "postprocess": json.dumps(post), "score": "mean mask probability inside the instance"}
