"""Pinned ONNX inference for the dinov3-hot building segmentation model.

Exported from lundaisociety/dinov3-hot @ dee030e (`dinov3-hot export -c conf/experiments/v5s.yaml`)
from the ViT-S checkpoint `kshitijrajsharma/dinov3-hot-buildings/dinov3s_upernet_hot.ckpt`.
Preprocessing constants mirror `dinov3_hot/serve.py`; change them only together with the model.
"""

import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
MODEL_FILE = "dinov3s_upernet_hot.onnx"
MODEL_SHA256 = {
    "dinov3s_upernet_hot.onnx": "ae638aa909e3cce1c7c4e2bf19381c6822c7d1b1446992ded371a95fcec23f66",
    "dinov3s_upernet_hot.onnx.data": "4f0c1032f17bac3a3a2c59fcbfef09e2fe55ad4e8d9f4df84a654bebd7df8edf",
}

# The dataset the pipeline reads, in the layout of `pipeline.layout`. Versions are numbered 0, 1, 2, ... and each is the
# tag v<version> of this repo (scripts/upload_hf.py), so switching versions only means changing DATASET_REVISION.
# Pin a commit once a version is pushed; a tag is enough while it is only built locally.
DATASET_REPO = "LundAISociety/hot-building-segmentation"
DATASET_REVISION = "v0"  # the original hotosm/vhr-building-segmentation data

# Per-channel normalisation for hotosm/vhr-building-segmentation (train split, 0-1 scale).
MEAN = np.array([0.4296737853453577, 0.4001659668453235, 0.34333372802741474], np.float32).reshape(3, 1, 1)
STD = np.array([0.2056069389373208, 0.16738555558380538, 0.1598986422586595], np.float32).reshape(3, 1, 1)
SIZE = 256
THRESHOLD = 0.5


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_model(models_dir: Path = MODELS_DIR) -> None:
    for name, expected in MODEL_SHA256.items():
        path = models_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing; see README for how to export it")
        actual = _sha256(path)
        if actual != expected:
            raise RuntimeError(f"{name} sha256 {actual} != pinned {expected}")


def load_session(models_dir: Path = MODELS_DIR, verify: bool = True) -> ort.InferenceSession:
    if verify:
        verify_model(models_dir)
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(str(models_dir / MODEL_FILE), providers=providers)


def preprocess(rgb_hwc_uint8: np.ndarray) -> np.ndarray:
    """HWC uint8 -> CHW float32, center-cropped to 256 like the training eval transform."""
    h, w, _ = rgb_hwc_uint8.shape
    top, left = (h - SIZE) // 2, (w - SIZE) // 2
    tile = rgb_hwc_uint8[top : top + SIZE, left : left + SIZE]
    return (tile.astype(np.float32).transpose(2, 0, 1) / 255.0 - MEAN) / STD


def predict_maps(session: ort.InferenceSession, images: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(mask_prob, distance), each [N, 256, 256]. distance is tanh-normalised to [-1, 1], positive
    inside buildings. The export has a static batch dim (8); pad to it."""
    inp = session.get_inputs()[0]
    batch = inp.shape[0]
    x = np.stack([preprocess(im) for im in images])
    masks, distances = [], []
    for i in range(0, len(x), batch):
        chunk = x[i : i + batch]
        n = len(chunk)
        if n < batch:
            chunk = np.concatenate([chunk, np.zeros((batch - n, 3, SIZE, SIZE), np.float32)])
        logits = session.run(None, {inp.name: chunk})[0][:n]
        masks.append(1.0 / (1.0 + np.exp(-logits[:, 0])))
        distances.append(np.tanh(logits[:, 2]))
    return np.concatenate(masks), np.concatenate(distances)


def predict(session: ort.InferenceSession, images: list[np.ndarray]) -> np.ndarray:
    """Mask probabilities, shape [N, 256, 256]."""
    return predict_maps(session, images)[0]


def _gaussian_kernel(size: int, sigma_frac: float = 0.125) -> np.ndarray:
    """Separable 2D Gaussian, peak-normalised to 1 (same as dinov3_hot.serve.gaussian_kernel)."""
    n = np.arange(size) - (size - 1) / 2.0
    w = np.exp(-0.5 * (n / (sigma_frac * size)) ** 2)
    k = np.outer(w, w)
    return (k / k.max()).astype(np.float32)


def _starts(length: int, stride: int) -> list[int]:
    starts = list(range(0, max(1, length - SIZE + 1), stride))
    if starts[-1] + SIZE < length:
        starts.append(length - SIZE)
    return starts


def predict_image_maps(
    session: ort.InferenceSession, rgb_hwc_uint8: np.ndarray, stride: int = 128
) -> tuple[np.ndarray, np.ndarray]:
    """(mask_prob, distance) [H, W] for an image of any size: Gaussian-blended 256px sliding window,
    mirroring dinov3_hot.serve.sliding_window_onnx. Images smaller than 256 are zero-padded."""
    h, w, _ = rgb_hwc_uint8.shape
    ph, pw = max(h, SIZE), max(w, SIZE)
    img = np.zeros((ph, pw, 3), np.uint8)
    img[:h, :w] = rgb_hwc_uint8

    positions = [(r, c) for r in _starts(ph, stride) for c in _starts(pw, stride)]
    tiles = [img[r : r + SIZE, c : c + SIZE] for r, c in positions]
    masks, distances = predict_maps(session, tiles)

    kernel = _gaussian_kernel(SIZE)
    mask_acc = np.zeros((ph, pw), np.float32)
    dist_acc = np.zeros((ph, pw), np.float32)
    weight = np.zeros((ph, pw), np.float32)
    for (r, c), m, d in zip(positions, masks, distances, strict=True):
        mask_acc[r : r + SIZE, c : c + SIZE] += m * kernel
        dist_acc[r : r + SIZE, c : c + SIZE] += d * kernel
        weight[r : r + SIZE, c : c + SIZE] += kernel
    return (mask_acc / weight)[:h, :w], (dist_acc / weight)[:h, :w]


def predict_image(session: ort.InferenceSession, rgb_hwc_uint8: np.ndarray, stride: int = 128) -> np.ndarray:
    """Mask probability [H, W] for an image of any size."""
    return predict_image_maps(session, rgb_hwc_uint8, stride=stride)[0]
