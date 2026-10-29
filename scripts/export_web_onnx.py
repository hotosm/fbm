"""Export a by-dataset model (frozen DINOv3 ViT-S/16 + decoder) as one ONNX graph for in-browser inference (map-inspector's Inference mode).

Input `image` uint8 [1, H, W, 3] RGB (any H, W; the benchmark chips are 256). The graph does what ByDataset.predict does: /255, bilinear
to 512, ImageNet normalisation, ViT, decoder, sigmoid, round(p * 255) -> output `maps` uint8 [1, 4, 512, 512] (interior, perimeter, vx, vy),
the `work` array the watershed reads. fp16 traces the attention scores in fp32 (`eager32`): in fp16, q.k of DINOv3's layer 0 overflows.
int8 quantises only MatMul/Gemm weights (dynamic); int8conv also the convolutions, which costs accuracy (strict PQ 0.439 against 0.454).

    uv run --with onnx --with onnxscript --with onnxconverter-common python scripts/export_web_onnx.py v0.4.1-lr-wide map-inspector/public/models
    ... export_web_onnx.py --weights outputs/runpod/<run>/out/dinov3_decoder_best.pt <empty folder>   (a local decoder, its config.json next to it)

Existing model_*.onnx in the folder are kept, not overwritten: export into an empty folder.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Protocol, Self

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src" / "training")]
import hot_worker.model as net

from predictions.models._common import fetch

MODELS = "LundAISociety/dinov3-building-segmenter-by-dataset"


class ViTConfig(Protocol):
    _attn_implementation: str  # transformers' private switch for the attention function


class ViT(net.Backbone, Protocol):
    """The transformers model as far as the training's own `Backbone` protocol describes it, and the config this script switches."""

    config: ViTConfig


def load_backbone(name: str, **kwargs: str) -> ViT:
    """The frozen DINOv3 in fp32, from the hub."""
    from transformers import AutoModel

    return AutoModel.from_pretrained(name, dtype=torch.float32, **kwargs)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # returns Unknown | Any


def run_onnx(path: Path, image: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """The `maps` output of an exported graph on the CPU."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {"image": image})[0]  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportReturnType]  # the stub's outputs are a union with sparse tensors, lists, dicts


def eager32(module: nn.Module, query: Tensor, key: Tensor, value: Tensor, attention_mask: Tensor | None, scaling: float | None = None,
            dropout: float = 0.0, **kwargs: object) -> tuple[Tensor, Tensor]:
    """DINOv3's eager attention with the scores in fp32: in fp16, q.k of layer 0 overflows (q reaches ~2000)."""
    scale: float = query.size(-1) ** -0.5 if scaling is None else scaling
    w = torch.matmul(query.float() * scale, key.float().transpose(2, 3))
    if attention_mask is not None:
        w = w + attention_mask
    w = nn.functional.softmax(w, dim=-1).to(value.dtype)
    return torch.matmul(w, value).transpose(1, 2).contiguous(), w


class Layers(tuple[Tensor, ...]):
    """The tapped layers as they are, for Decoder.forward, which only unbinds them: stacked, they make a 5-d Concat whose WebGPU shader
    Firefox (naga, Metal) fails to compile."""

    def unbind(self, dim: int) -> Self:
        return self


class Full(nn.Module):
    mean: Tensor
    std: Tensor

    def __init__(self, vit: ViT, decoder: net.Decoder, cfg: dict[str, Any] | None = None):  # cfg: json, as Decoder.from_state takes it
        """`cfg`: the run's config.json (img_size, vit_size, taps, token_pool, encoder); {} = the published 512 px, taps 2,5,8,11 model."""
        super().__init__()
        cfg = cfg or {}
        self.vit, self.decoder = vit, decoder
        self.out = cfg.get("img_size", 512)
        self.vit_size = cfg.get("vit_size") or self.out
        _, default_taps, self.dim = net.ENCODERS[cfg.get("encoder", "vits16")]
        self.taps = tuple(int(t) for t in cfg["taps"].split(",")) if cfg.get("taps") else default_taps
        self.token_pool = cfg.get("token_pool", -1)
        self.register_buffer("mean", torch.tensor(net.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(net.STD).view(1, 3, 1, 1))

    def forward(self, image: Tensor) -> Tensor:
        x = image.permute(0, 3, 1, 2).to(self.mean.dtype) / 255
        n = self.out
        xn = (F.interpolate(x, size=(n, n), mode="bilinear", align_corners=False) - self.mean) / self.std
        xs = xn if self.vit_size == n else F.interpolate(xn, size=(self.vit_size,) * 2, mode="bilinear", align_corners=False)
        g = self.vit_size // 16
        if isinstance(self.dim, int) and self.token_pool < 0:
            hidden = self.vit(pixel_values=xs, output_hidden_states=True).hidden_states  # a truncated ViT (load_vit) has only the blocks up to the last tap
            feats = Layers(self.vit.norm(hidden[i + 1])[:, 1 + net.REGISTERS :].reshape(1, g, g, self.dim).permute(0, 3, 1, 2) for i in self.taps)
        else:  # token pooling or a ConvNeXt: the training's encode, as a list (no 5-d stack)
            out = net.encode(self.vit, xs, g, self.taps, self.dim, self.token_pool)
            feats = Layers(out.unbind(1) if isinstance(out, torch.Tensor) else out)
        p = torch.sigmoid(self.decoder(feats, (n, n), xn))
        if n != 512:  # map-inspector's watershed reads 512 px maps
            p = F.interpolate(p, size=(512, 512), mode="bilinear", align_corners=False)
        return torch.round(p * 255).to(torch.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", help="folder of the model repo, e.g. v0.4.1-lr-wide (or --weights)")
    ap.add_argument("out", type=Path)
    ap.add_argument("--weights", type=Path, help="a local decoder instead of the folder's, with its run's config.json next to it")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import json

    from huggingface_hub import hf_hub_download  # pyright: ignore[reportUnknownVariableType]  # the stub's tqdm_class parameter is partly unknown

    assert bool(args.folder) != bool(args.weights), "give a model repo folder or --weights"
    config = args.weights.with_name("config.json") if args.weights else Path(hf_hub_download(MODELS, f"{args.folder}/config.json"))
    cfg = json.loads(config.read_text())
    encoder = cfg.get("encoder", "vits16")
    vit = load_backbone(net.ENCODERS[encoder][0], **({} if encoder.startswith("convnext") else {"attn_implementation": "eager"}))
    taps = tuple(int(t) for t in cfg["taps"].split(",")) if cfg.get("taps") else net.ENCODERS[encoder][1]
    if not encoder.startswith("convnext"):
        vit.model.layer = vit.model.layer[: max(taps) + 1]  # truncated ViT: the later blocks are not in the graph
    vit = vit.eval().requires_grad_(False)
    state = torch.load((args.weights or fetch(f"hub:{MODELS}/{args.folder}/dinov3_decoder.pt").path), map_location="cpu")
    decoder = net.Decoder.from_state(state, cfg).eval().fold_norms()
    model = Full(vit, decoder, cfg).eval()

    dummy = torch.randint(0, 255, (1, 256, 256, 3), dtype=torch.uint8)
    fp32 = args.out / "model_fp32.onnx"
    if not fp32.exists():
        torch.onnx.export(model, (dummy,), str(fp32), input_names=["image"], output_names=["maps"], opset_version=17, dynamo=False,  # pyright: ignore[reportUnknownMemberType]  # export has a partly unknown signature
                          dynamic_axes={"image": {1: "h", 2: "w"}})
    fp16 = args.out / "model_fp16.onnx"
    if not fp16.exists():  # traced in half precision (attention scores in fp32): the uint8 input and output stay as they are
        from transformers import AttentionInterface

        AttentionInterface.register("eager32", eager32)  # pyright: ignore[reportUnknownMemberType]  # register takes an untyped callable
        vit.config._attn_implementation = "eager32"  # pyright: ignore[reportPrivateUsage]  # the switch that picks the attention function
        torch.onnx.export(Full(vit, decoder, cfg).half().eval(), (dummy,), str(fp16), input_names=["image"], output_names=["maps"], opset_version=17,  # pyright: ignore[reportUnknownMemberType]  # as above
                          dynamo=False, dynamic_axes={"image": {1: "h", 2: "w"}})

    from onnxruntime.quantization import QuantType, quantize_dynamic  # pyright: ignore[reportUnknownVariableType]  # quantize_dynamic is partly unknown

    if not (args.out / "model_int8.onnx").exists():
        quantize_dynamic(str(fp32), str(args.out / "model_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    if not (args.out / "model_int8conv.onnx").exists():
        quantize_dynamic(str(fp32), str(args.out / "model_int8conv.onnx"), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv"])

    model.float()
    vit.config._attn_implementation = "eager"  # pyright: ignore[reportPrivateUsage]  # back to the plain attention
    with torch.no_grad():
        ref: NDArray[np.uint8] = model(dummy).numpy()  # Module.__call__ is untyped
    for f in sorted(args.out.glob("model_*.onnx")):
        got = run_onnx(f, dummy.numpy())
        d = np.abs(got.astype(int) - ref.astype(int))
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB, max |diff| {d.max()}, mean {d.mean():.3f} (of 255) vs PyTorch fp32")


if __name__ == "__main__":
    main()
