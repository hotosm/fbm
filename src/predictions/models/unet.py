"""A segmentation_models_pytorch U-Net with three heads (mask, distance, boundary), like nilsho01/unet-effb4-dist3-buildings. Needs segmentation-models-pytorch==0.3.4, efficientnet-pytorch, timm,
pretrainedmodels, scipy and scikit-image (`uv run --with ...`)."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Self

import numpy as np
from huggingface_hub import HfApi
from numpy.typing import NDArray

from inference import postprocess_edt
from predictions.model import Instances, Maps, Prediction, PredictionModel, add_threshold_argument, register, thresholds_of
from predictions.models._common import git_commit, hf_hub_download
from predictions.watersheds import Edt

if TYPE_CHECKING:
    import torch

DEFAULT_REPO = "nilsho01/unet-effb4-dist3-buildings"


def _unet() -> "torch.nn.Module":
    """The untrained network. segmentation-models-pytorch is optional (see the docstring), so it is not in every environment."""
    import segmentation_models_pytorch as smp  # pyright: ignore[reportMissingImports]  # optional, imported when the model loads

    return smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=3)  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # untyped package


@register
class UNet(PredictionModel):
    """A U-Net with an EfficientNet encoder and three heads (mask, distance, boundary), by default nilsho01/unet-effb4-dist3-buildings."""

    key = "unet"
    channels = ("mask", "distance", "boundary")  # the distance channel finds the seeds of the buildings

    def __init__(self, repo: str, revision: str | None, pairs: Sequence[str] = ()) -> None:
        self.repo = repo
        self.revision = HfApi().model_info(repo, revision=revision).sha or "main"
        with open(hf_hub_download(repo, "best_threshold.json", revision=self.revision)) as f:
            threshold: float = json.load(f)["threshold"]  # the mask threshold the model was selected at
        self.watershed = Edt(postprocess_edt.Settings(mask_thresh=threshold)).with_settings(thresholds_of(pairs))

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        add_threshold_argument(parser)
        parser.add_argument("--repo", default=DEFAULT_REPO, help=f"hub repo with best.pth and best_threshold.json (default {DEFAULT_REPO})")
        parser.add_argument("--revision", help="commit or branch of the repo (default: its latest)")

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> Self:
        return cls(args.repo, args.revision, args.threshold)

    def load(self, device: str | None = None) -> None:
        import torch

        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
        )
        net = _unet()
        state = torch.load(hf_hub_download(self.repo, "best.pth", revision=self.revision), map_location="cpu", weights_only=False)
        net.load_state_dict(
            state["model"] if "model" in state else state
        )  # the file is a plain state dict, though the model card says otherwise
        self.net = net.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def predict(self, tiles: NDArray[np.uint8]) -> Prediction:
        import torch

        with torch.no_grad():
            x = torch.from_numpy(tiles).to(self.device).permute(0, 3, 1, 2).float() / 255  # pyright: ignore[reportUnknownMemberType]  # torch leaves the ndarray unannotated
            p = torch.sigmoid(self.net((x - self.mean) / self.std)).float().cpu().numpy()  # channels: mask, distance, boundary
        return Prediction({"mask": p[:, 0], "distance": p[:, 1], "boundary": p[:, 2]})

    def instances(self, maps: Maps) -> Instances:
        return Instances(self.watershed.instances(maps), maps[0])

    def provenance(self) -> dict[str, str]:
        code = self.watershed.code
        post = {
            "source": f"README of {self.repo}",
            "file": str(code.relative_to(Path(__file__).resolve().parents[3])),
            "commit": git_commit(code),
            "repo": "lundaisociety/dataset-hot",
            "watershed": self.watershed.name,
            "thresholds": self.watershed.settings(),
        }
        return {
            "repo": self.repo,
            "revision": self.revision,
            "description": "U-Net with an EfficientNet encoder and three heads",
            "postprocess": json.dumps(post),
            "score": "mean mask probability inside the instance",
        }
