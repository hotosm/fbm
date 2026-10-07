"""Predict the building mask for a single image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from inference.model import THRESHOLD, load_session, predict_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a building mask for one RGB image")
    parser.add_argument("image", type=Path, help="Input image (png/jpg/tif, RGB)")
    parser.add_argument("--out", type=Path, default=None, help="Binary mask PNG (default: <image>_mask.png)")
    parser.add_argument("--prob", type=Path, default=None, help="Also save probability map (.png 0-255 or .npy)")
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--stride", type=int, default=128, help="Sliding-window stride for images > 256px")
    args = parser.parse_args()

    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    prob = predict_image(load_session(), rgb, stride=args.stride)

    out = args.out or args.image.with_name(f"{args.image.stem}_mask.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(((prob > args.threshold) * 255).astype(np.uint8)).save(out)
    print(f"mask: {out}  ({rgb.shape[1]}x{rgb.shape[0]}, {(prob > args.threshold).mean():.1%} building)")

    if args.prob is not None:
        args.prob.parent.mkdir(parents=True, exist_ok=True)
        if args.prob.suffix == ".npy":
            np.save(args.prob, prob)
        else:
            Image.fromarray((prob * 255).round().astype(np.uint8)).save(args.prob)
        print(f"prob: {args.prob}")


if __name__ == "__main__":
    main()
