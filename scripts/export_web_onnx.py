"""Export a by-dataset model (frozen DINOv3 ViT-S/16 + decoder) as one ONNX graph for in-browser inference (map-inspector's Inference mode).

Input `image` uint8 [1, H, W, 3] RGB (any H, W; the benchmark chips are 256). The graph does what ByDataset.predict does: /255, bilinear
to 512, ImageNet normalisation, ViT, decoder, sigmoid, round(p * 255) -> output `maps` uint8 [1, 4, 512, 512] (interior, perimeter, vx, vy),
the `work` array the watershed reads. fp16 traces the attention scores in fp32 (`eager32`): in fp16, q.k of DINOv3's layer 0 overflows.
int8 quantises only MatMul/Gemm weights (dynamic); int8conv also the convolutions, which costs accuracy (strict PQ 0.439 against 0.454).

    uv run --with onnx --with onnxscript --with onnxconverter-common python scripts/export_web_onnx.py v0.4.1-lr-wide map-inspector/public/models
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from predictions.models import _dinov3  # noqa: E402
from predictions.models._common import fetch  # noqa: E402

MODELS = "LundAISociety/dinov3-building-segmenter-by-dataset"


def eager32(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kwargs):
    """DINOv3's eager attention with the scores in fp32: in fp16, q.k of layer 0 overflows (q reaches ~2000)."""
    scaling = query.size(-1) ** -0.5 if scaling is None else scaling
    w = torch.matmul(query.float() * scaling, key.float().transpose(2, 3))
    if attention_mask is not None:
        w = w + attention_mask
    w = nn.functional.softmax(w, dim=-1).to(value.dtype)
    return torch.matmul(w, value).transpose(1, 2).contiguous(), w


class Layers(tuple):
    """The tapped layers as they are, for Decoder.forward, which only unbinds them: stacked, they make a 5-d Concat whose WebGPU shader
    Firefox (naga, Metal) fails to compile."""

    def unbind(self, dim):
        return self


class Full(nn.Module):
    def __init__(self, vit, decoder):
        super().__init__()
        self.vit, self.decoder = vit, decoder
        self.register_buffer("mean", torch.tensor(_dinov3.MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(_dinov3.STD).view(1, 3, 1, 1))

    def forward(self, image):
        x = image.permute(0, 3, 1, 2).to(self.mean.dtype) / 255
        xn = (F.interpolate(x, size=(512, 512), mode="bilinear", align_corners=False) - self.mean) / self.std
        hidden = self.vit(pixel_values=xn, output_hidden_states=True).hidden_states
        g = _dinov3.GRID
        feats = Layers(self.vit.norm(hidden[i + 1])[:, 1 + _dinov3.REGISTERS :].reshape(1, g, g, _dinov3.DIM).permute(0, 3, 1, 2) for i in _dinov3.LAYERS)
        p = torch.sigmoid(self.decoder(feats, (512, 512), xn))
        return torch.round(p * 255).to(torch.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModel

    vit = AutoModel.from_pretrained(_dinov3.VIT, dtype=torch.float32, attn_implementation="eager").eval().requires_grad_(False)
    state = torch.load(fetch(f"hub:{MODELS}/{args.folder}/dinov3_decoder.pt").path, map_location="cpu")
    decoder = _dinov3.Decoder(out=4, fine=state["up1.conv.block.0.weight"].shape[0] // 64).eval()
    decoder.load_state_dict(state)
    model = Full(vit, decoder).eval()

    dummy = torch.randint(0, 255, (1, 256, 256, 3), dtype=torch.uint8)
    fp32 = args.out / "model_fp32.onnx"
    if not fp32.exists():
        torch.onnx.export(model, (dummy,), str(fp32), input_names=["image"], output_names=["maps"], opset_version=17, dynamo=False,
                          dynamic_axes={"image": {1: "h", 2: "w"}})
    fp16 = args.out / "model_fp16.onnx"
    if not fp16.exists():  # traced in half precision (attention scores in fp32): the uint8 input and output stay as they are
        from transformers import AttentionInterface

        AttentionInterface.register("eager32", eager32)
        vit.config._attn_implementation = "eager32"
        torch.onnx.export(Full(vit, decoder).half().eval(), (dummy,), str(fp16), input_names=["image"], output_names=["maps"], opset_version=17,
                          dynamo=False, dynamic_axes={"image": {1: "h", 2: "w"}})

    from onnxruntime.quantization import QuantType, quantize_dynamic

    if not (args.out / "model_int8.onnx").exists():
        quantize_dynamic(str(fp32), str(args.out / "model_int8.onnx"), weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"])
    if not (args.out / "model_int8conv.onnx").exists():
        quantize_dynamic(str(fp32), str(args.out / "model_int8conv.onnx"), weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv"])

    model.float()
    vit.config._attn_implementation = "eager"
    with torch.no_grad():
        ref = model(dummy).numpy()
    import onnxruntime as ort

    for f in sorted(args.out.glob("model_*.onnx")):
        s = ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
        got = s.run(None, {"image": dummy.numpy()})[0]
        d = np.abs(got.astype(int) - ref.astype(int))
        print(f"{f.name}: {f.stat().st_size / 1e6:.1f} MB, max |diff| {d.max()}, mean {d.mean():.3f} (of 255) vs PyTorch fp32")


if __name__ == "__main__":
    main()
