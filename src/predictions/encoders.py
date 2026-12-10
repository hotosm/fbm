"""The frozen DINOv3 encoders the by-dataset decoders were trained on, and how to tell which one a model used from its model card.

The ViT-L/16 and the ConvNeXt-T together are `training.hot_worker.config.ENCODER` (v1.1-b on), the ViT-S/16 `VIT`; the ViT-L/16 alone (v1.0-a to v1.1), the ConvNeXt-L
(v1.0-c) and the other ViTs (ViT-B/16 and the ViT-L/16 pretrained on satellite images) were trained with earlier code or `model_encoders.py` of the model repo: the same
decoder on the tapped blocks of another ViT. The satellite one takes its own colour statistics.
"""

from dataclasses import dataclass

type Json = None | bool | int | float | str | list[Json] | dict[str, Json]

IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
SATELLITE = (
    (0.430, 0.411, 0.296),
    (0.213, 0.156, 0.143),
)  # the statistics of the images the sat493m encoder was pretrained on


@dataclass(frozen=True)
class Encoder:
    repo: str  # the hub id of the ViT or ConvNeXt; for two encoders together, theirs joined with "+"
    taps: tuple[int, ...]  # the blocks of a ViT whose output goes to the decoder; none for a ConvNeXt, whose four stages all do
    dim: int  # channels of the first map the decoder takes: the ViT's, or the ConvNeXt's deepest stage
    mean: tuple[float, float, float] = IMAGENET[0]
    std: tuple[float, float, float] = IMAGENET[1]
    convolutional: bool = False
    pair: tuple["Encoder", "Encoder"] | None = None  # a ViT and a ConvNeXt whose maps one decoder fuses (`hot_worker.model.encode_both`)


VITL = Encoder("facebook/dinov3-vitl16-pretrain-lvd1689m", (5, 11, 17, 23), 1024)
CONVNEXT_T = Encoder("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", (), 768, convolutional=True)
HRNET_W48 = Encoder("timm/hrnet_w48_ssld.paddle_in1k", (), 384, convolutional=True)  # v1.1-e: the branch outputs of a timm HRNet (`hot_worker.model.HrNet`)

ENCODERS = (
    Encoder("facebook/dinov3-vits16-pretrain-lvd1689m", (2, 5, 8, 11), 384),
    Encoder("facebook/dinov3-vitb16-pretrain-lvd1689m", (2, 5, 8, 11), 768),
    VITL,
    Encoder("facebook/dinov3-vitl16-pretrain-sat493m", (5, 11, 17, 23), 1024, *SATELLITE),
    Encoder("facebook/dinov3-convnext-large-pretrain-lvd1689m", (), 1536, convolutional=True),
    CONVNEXT_T,
    Encoder(f"{VITL.repo}+{CONVNEXT_T.repo}", (), CONVNEXT_T.dim, pair=(VITL, CONVNEXT_T)),  # its first map: the ConvNeXt's deepest stage
    HRNET_W48,
    Encoder(f"{VITL.repo}+{HRNET_W48.repo}", (), HRNET_W48.dim, pair=(VITL, HRNET_W48)),  # the same, the HRNet's deepest branch
)


def encoder_of(card: dict[str, Json]) -> Encoder:
    """The encoder a model card names (`model.encoder`: "facebook/dinov3-vitl16-pretrain-lvd1689m (frozen, not included)"), the ViT-S/16 when it names none."""
    model = card.get("model")
    named = model.get("encoder") if isinstance(model, dict) else card.get("encoder")
    if not isinstance(named, str):
        return ENCODERS[0]
    repo = named.split()[0]
    return next((e for e in ENCODERS if e.repo == repo), ENCODERS[0])


def output_text(card: dict[str, Json]) -> str:
    """The `output` line of a model card ("3 channels at 512 px: interior seeds, building perimeter, contact dams (sigmoid)"), or ""."""
    model = card.get("model")
    text = model.get("output") if isinstance(model, dict) else card.get("output")
    return text if isinstance(text, str) else ""
