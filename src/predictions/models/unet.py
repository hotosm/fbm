"""A segmentation_models_pytorch U-Net with three heads (mask, distance, boundary), like nilsho01/unet-effb4-dist3-buildings. Needs segmentation-models-pytorch==0.3.4, efficientnet-pytorch, timm,
pretrainedmodels, scipy and scikit-image (`uv run --with ...`)."""

import argparse
import json
from typing import TYPE_CHECKING, Self

import numpy as np
from huggingface_hub import HfApi
from numpy.typing import NDArray

from predictions.model import Instances, Prediction, PredictionModel, Work, register
from predictions.models._common import hf_hub_download

if TYPE_CHECKING:
    import torch

DEFAULT_REPO = "nilsho01/unet-effb4-dist3-buildings"


def _unet() -> "torch.nn.Module":
    """The untrained network. segmentation-models-pytorch is optional (see the docstring), so it is not in every environment."""
    import segmentation_models_pytorch as smp  # pyright: ignore[reportMissingImports]  # optional, imported when the model loads

    return smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=3)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # untyped package


def _seeds(mask: NDArray[np.bool_]) -> NDArray[np.int32]:
    """The connected regions of `mask`, numbered from 1."""
    import scipy.ndimage as ndi

    return ndi.label(mask)[0]


def _distance(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Euclidean distance of each pixel of `mask` to the nearest background pixel."""
    import scipy.ndimage as ndi

    return ndi.distance_transform_edt(mask)


def _basins(mask: NDArray[np.bool_], seeds: NDArray[np.int32]) -> NDArray[np.int32]:
    """Watershed of the distance transform of `mask` from `seeds`, within `mask`."""
    from skimage.segmentation import watershed  # pyright: ignore[reportMissingImports, reportUnknownVariableType]  # optional, imported when instances are made

    return watershed(-_distance(mask), markers=seeds, mask=mask)  # pyright: ignore[reportUnknownVariableType]  # untyped package


@register
class UNet(PredictionModel):
    """A U-Net with an EfficientNet encoder and three heads (mask, distance, boundary), by default nilsho01/unet-effb4-dist3-buildings."""

    key = "unet"
    channels = ("mask", "boundary")  # the distance channel is only used to find the buildings

    def __init__(self, repo: str, revision: str | None) -> None:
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
        import torch

        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"))
        net = _unet()
        state = torch.load(hf_hub_download(self.repo, "best.pth", revision=self.revision), map_location="cpu", weights_only=False)
        net.load_state_dict(state["model"] if "model" in state else state)  # the file is a plain state dict, though the model card says otherwise
        self.net = net.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            p = torch.sigmoid(self.net((x - self.mean) / self.std)).float().cpu().numpy()  # channels: mask, distance, boundary
        return Prediction({"mask": p[:, 0], "boundary": p[:, 2]}, p[:, :2].astype(np.float16))

    def instances(self, work: Work) -> Instances:
        mask, edt = work[0].astype(np.float32), work[1].astype(np.float32)
        fg = mask > self.threshold
        if not fg.any():
            return Instances(np.zeros(fg.shape, np.int32), mask)
        seeds = _seeds((edt > 0.5) & fg)
        labels = _basins(fg, seeds)  # fg regions without a seed stay background, as in the model card
        return Instances(labels.astype(np.int32), mask)

    def provenance(self) -> dict[str, str]:
        post = {"source": f"README of {self.repo}", "threshold": self.threshold, "seeds": "label((edt > 0.5) & mask)", "watershed": "on -distance_transform_edt(mask), within the mask; mask regions without a seed are dropped"}
        return {"repo": self.repo, "revision": self.revision, "description": "U-Net with an EfficientNet encoder and three heads", "postprocess": json.dumps(post), "score": "mean mask probability inside the instance"}
