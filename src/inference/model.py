"""ONNX inference for LundAISociety/dinov3-building-segmenter-v1 (torch-free).

The model is a frozen DINOv3 ViT-S/16 with a trained decoder, and predicts three maps per 256 px tile: interior seeds (the
cores of buildings), building perimeters, and contact dams (the seams between buildings that touch). `inference.postprocess`
turns them into building instances. The ONNX files are in the hub repo's `onnx/` folder, made by `scripts/export_onnx.py`,
and are pinned here by revision and checksum; `load_session` downloads them once.
"""

import hashlib
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"  # git-ignored; one folder per pinned revision
MODEL_REPO = "LundAISociety/dinov3-building-segmenter-v1"
MODEL_REVISION = "136405b2a6165e5a04201c17b66076e1b2df955e"
MODEL_FILE = "onnx/dinov3_building_segmenter.onnx"
MODEL_SHA256 = {
    "onnx/dinov3_building_segmenter.onnx": "ae75ae2ee259681413babe6728c1cd668196cdd3e7045ea2e31756b40c687d9c",
    "onnx/dinov3_building_segmenter.onnx.data": "aa218a60867312a156cba6192e97a66f296de317496acf0e8ca1f374c935ed89",
}

# The dataset the pipeline reads, in the layout of `pipeline.layout`. Versions are numbered 0, 1, 2, ... and each is the
# tag v<version> of this repo (scripts/upload_hf.py), so switching versions only means changing DATASET_REVISION.
# Pin a commit once a version is pushed; a tag is enough while it is only built locally.
DATASET_REPO = "LundAISociety/hot-building-segmentation"
DATASET_REVISION = "v0"  # the original hotosm/vhr-building-segmentation data

# ImageNet normalisation, which the ViT backbone was trained with (the model upsamples a 256 px tile to 512 px itself).
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(3, 1, 1)
SIZE = 256


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_session(verify: bool = True) -> ort.InferenceSession:
    """The model, downloaded from the hub at the pinned revision and checked against its pinned checksums.

    The files go to `MODELS_DIR/<revision>/` as plain files rather than the hub cache's symlinks, because onnxruntime
    refuses weights stored beside the graph (`.onnx.data`) when they resolve to somewhere outside the model's folder."""
    folder = MODELS_DIR / MODEL_REVISION
    paths = {name: Path(hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, local_dir=folder)) for name in MODEL_SHA256}
    if verify:
        for name, expected in MODEL_SHA256.items():
            actual = _sha256(paths[name])
            if actual != expected:
                raise RuntimeError(f"{name} sha256 {actual} != pinned {expected}")
    return ort.InferenceSession(str(paths[MODEL_FILE]), providers=_providers())


def _providers() -> list:
    """Where the model runs: CUDA if onnxruntime has it, else CoreML (the GPU of an Apple chip, about 4x faster than its
    CPU cores), else the CPU. Set HOT_ONNX_DEVICE=cpu to force the CPU: the other devices round slightly differently
    (logits within about 1e-3), so a run to be reproduced on another machine should use the CPU.

    CoreML compiles the model on first use, about 30 s, and keeps the result in `MODELS_DIR/coreml-cache`."""
    available = ort.get_available_providers()
    if os.environ.get("HOT_ONNX_DEVICE") == "cpu":
        return ["CPUExecutionProvider"]
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if "CoreMLExecutionProvider" in available:
        coreml = {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL", "ModelCacheDirectory": str(MODELS_DIR / "coreml-cache")}
        return [("CoreMLExecutionProvider", coreml), "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def preprocess(rgb_hwc_uint8: np.ndarray) -> np.ndarray:
    """HWC uint8 -> CHW float32, center-cropped to 256, normalised."""
    h, w, _ = rgb_hwc_uint8.shape
    top, left = (h - SIZE) // 2, (w - SIZE) // 2
    tile = rgb_hwc_uint8[top : top + SIZE, left : left + SIZE]
    return (tile.astype(np.float32).transpose(2, 0, 1) / 255.0 - MEAN) / STD


Maps = tuple[np.ndarray, np.ndarray, np.ndarray]  # interior, boundary, contact probabilities


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def predict_maps(session: ort.InferenceSession, images: list[np.ndarray]) -> Maps:
    """(interior, boundary, contact) probabilities, each [N, 256, 256]. The export has a static batch dim (8); pad to it."""
    inp = session.get_inputs()[0]
    batch = inp.shape[0]
    x = np.stack([preprocess(im) for im in images])
    out = []
    for i in range(0, len(x), batch):
        chunk = x[i : i + batch]
        n = len(chunk)
        if n < batch:
            chunk = np.concatenate([chunk, np.zeros((batch - n, 3, SIZE, SIZE), np.float32)])
        out.append(_sigmoid(np.asarray(session.run(None, {inp.name: chunk})[0])[:n]))
    logits = np.concatenate(out)
    return logits[:, 0], logits[:, 1], logits[:, 2]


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


def predict_image_maps(session: ort.InferenceSession, rgb_hwc_uint8: np.ndarray, stride: int = 128) -> Maps:
    """(interior, boundary, contact) probabilities [H, W] for an image of any size: Gaussian-blended 256 px sliding
    window. Images smaller than 256 are zero-padded."""
    h, w, _ = rgb_hwc_uint8.shape
    ph, pw = max(h, SIZE), max(w, SIZE)
    img = np.zeros((ph, pw, 3), np.uint8)
    img[:h, :w] = rgb_hwc_uint8

    positions = [(r, c) for r in _starts(ph, stride) for c in _starts(pw, stride)]
    tiles = [img[r : r + SIZE, c : c + SIZE] for r, c in positions]
    maps = predict_maps(session, tiles)

    kernel = _gaussian_kernel(SIZE)
    acc = [np.zeros((ph, pw), np.float32) for _ in maps]
    weight = np.zeros((ph, pw), np.float32)
    for k, (r, c) in enumerate(positions):
        for a, m in zip(acc, maps, strict=True):
            a[r : r + SIZE, c : c + SIZE] += m[k] * kernel
        weight[r : r + SIZE, c : c + SIZE] += kernel
    interior, boundary, contact = ((a / weight)[:h, :w] for a in acc)
    return interior, boundary, contact
