# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch>=2.8", "torchvision", "transformers==5.19.0", "datasets>=4.0", "huggingface_hub", "numpy", "opencv-python-headless", "shapely", "geopandas", "polymetrics>=0.2.2", "pillow", "rasterio", "affine", "pyarrow", "scipy", "scikit-image", "segmentation-models-pytorch==0.3.4", "efficientnet-pytorch", "timm", "pretrainedmodels"]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
# torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'linux'" }]
# ///
# runs ON the GPU pod, one stage for each variant, started by finetune_pod.py, which ships it with finetune/ and the pipeline modules that uses.
"""One variant of the fine-tuning benchmark (`finetune.cli`) on the pod: the recipe of `finetune.recipe` with the changes of the variant, on every project of the split.

    HOT_SCORER=<commit> HOT_PROCS=<n> uv run finetune_worker.py <variant>

`base` runs N = 0 only, the published model, which every variant is compared with; each variant then links its projects, its N = 0 run, the matched tiles and the
downloaded dataset from it, so they are made once. `base-retune` scores N = 0 again with the watershed settings retuned for each N (`finetune.retune`), each variant
its fine-tunes. The results, the tile scores, the retuned settings and the fine-tuned decoders (the step validation chose) with their losses go to
`out/<variant>.tar`, also when the stage fails part way, which the launcher copies off the pod.
"""

import os
import sys
import tarfile
from pathlib import Path
from typing import NamedTuple

from finetune import cli, recipe

WEIGHTS = "hub:LundAISociety/hot-models/v1.1/decoder.pt"
DATASET = "hub:LundAISociety/hot-building-segmentation@v1.1"
REVISION = "v1.1"
POLYGONS = ("100", "200")
BASE = "base"
BASE_RETUNE = "base-retune"  # N = 0 with the settings retuned on what each N has, once for all variants
ROOT = Path("finetune")
SHARED = ("projects", "match", "runs/v1.1-p0", "models/v1.1-p0", "results/v1.1-p0.json")  # of BASE's revision folder


class Variant(NamedTuple):
    learning_rate: float
    l2_to_base: float
    whole_decoder: bool
    recolour_matched: bool
    augment_matched: bool
    description: str  # the change's description in the metrics repo


VARIANTS = {
    "plain-head": Variant(
        1e-4,
        1e-4,
        False,
        False,
        False,
        "fine-tune of the output head on N labels of each unseen test project plus 400 matched tiles of the training split with their own colours (lr 1e-4, L2 to the published head 1e-4)",
    ),
    "plain-decoder": Variant(
        3e-4,
        0.0,
        True,
        False,
        False,
        "the same, the whole decoder at 3e-4 without the pull to the published weights",
    ),
    "recolour-aug-head": Variant(
        1e-4,
        1e-4,
        False,
        True,
        True,
        "fine-tune of the output head on N labels of each unseen test project plus 400 matched tiles of the training split, recoloured to the project and colour-augmented (lr 1e-4, L2 to the published head 1e-4)",
    ),
    "recolour-aug-decoder": Variant(
        3e-4,
        0.0,
        True,
        True,
        True,
        "the whole decoder at 3e-4 without the pull to the published weights, on N labels plus 400 matched tiles recoloured to the project and colour-augmented",
    ),
}


def share(variant: Path) -> None:
    """Link what BASE made into the variant's folder."""
    base = (ROOT / BASE).resolve()
    for part in SHARED:
        link = variant / REVISION / part
        link.parent.mkdir(parents=True, exist_ok=True)
        if part == "match":  # base does not choose matched tiles: the variants write them, through the link, to base's folder
            (base / REVISION / part).mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(base / REVISION / part)
    if not (variant / "work").exists():
        (variant / "work").symlink_to(base / "work")


def pack(name: str, folder: Path) -> None:
    """What a variant's run made, but the predictions, into out/<name>.tar: results, tile scores, retuned settings, and the fine-tuned decoders with their losses."""
    Path("out").mkdir(exist_ok=True)
    revision = folder / REVISION
    with tarfile.open(Path("out") / f"{name}.tar", "w") as tar:
        for path in sorted(
            [
                *revision.glob("projects/*/pool.json"),  # the split, which the change is checked against the metrics repo's benchmark with
                *revision.glob("results/*.json"),
                *revision.glob("models/*/tile_scores/*.parquet"),
                *revision.glob("runs/*/decoders/*/*.json"),
                *revision.glob("runs/*/decoders/*/decoder.pt"),
                *revision.glob("runs/*/retune/*.json"),
            ]
        ):
            relative = path.relative_to(revision)
            if any((revision / Path(*relative.parts[: i + 1])).is_symlink() for i in range(len(relative.parts))):
                continue  # what is linked from base is in base's tar
            tar.add(path, arcname=f"{name}/{relative}")


def main() -> None:
    name = sys.argv[1]
    folder = ROOT / name
    polygons: tuple[str, ...] = ("0",)
    if name == BASE_RETUNE:
        share(folder)
        polygons = POLYGONS
    elif name != BASE:
        if name not in VARIANTS:
            sys.exit(f"no variant {name}: {', '.join(VARIANTS)}")
        v = VARIANTS[name]
        recipe.LEARNING_RATE, recipe.L2_TO_BASE, recipe.WHOLE_DECODER = v.learning_rate, v.l2_to_base, v.whole_decoder
        recipe.RECOLOUR_MATCHED, recipe.AUGMENT_MATCHED = v.recolour_matched, v.augment_matched
        share(folder)
        polygons = POLYGONS
    args = [
        "--weights",
        WEIGHTS,
        "--dataset",
        DATASET,
        "--polygons",
        *polygons,
        "--out",
        str(folder),
        "--device",
        "cuda",
        "--workers",
        os.environ["HOT_PROCS"],
    ]
    try:
        cli.main(args, os.environ["HOT_SCORER"], finetunes=name in VARIANTS, retune_base=name == BASE_RETUNE)
    finally:
        pack(name, folder)


if __name__ == "__main__":
    main()
