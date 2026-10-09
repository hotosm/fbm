"""Predict the building mask for a single image."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from inference.model import load_session, predict_image_maps
from inference.postprocess import building_mask


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a building mask for one RGB image")
    parser.add_argument("image", type=Path, help="Input image (png/jpg/tif, RGB)")
    parser.add_argument("--out", type=Path, default=None, help="Binary mask PNG (default: <image>_mask.png)")
    parser.add_argument("--maps", type=Path, default=None, help="Also save the interior, boundary and contact probabilities as a [3, H, W] .npy")
    parser.add_argument("--stride", type=int, default=128, help="Sliding-window stride for images > 256px")
    args = parser.parse_args()

    rgb = np.asarray(Image.open(args.image).convert("RGB"))
    maps = predict_image_maps(load_session(), rgb, stride=args.stride)
    mask = building_mask(*maps)

    out = args.out or args.image.with_name(f"{args.image.stem}_mask.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(out)
    print(f"mask: {out}  ({rgb.shape[1]}x{rgb.shape[0]}, {mask.mean():.1%} building)")

    if args.maps is not None:
        args.maps.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.maps, np.stack(maps))
        print(f"maps: {args.maps}")


if __name__ == "__main__":
    main()
