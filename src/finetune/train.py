"""Fine-tune the decoder of a published model on the start of a project's pool.

The samples are made as in training (`hot_worker.data.WindowedTiles`: windows shifted, zoomed and turned around a tile, seeing only the tiles that are
trained on, so no label of the eval part), with the training's colour augmentation and loss. The encoder is frozen and the steps are `recipe.STEPS` whatever
the number of tiles; the decoder of the last step is kept, since there is nothing to choose an epoch with.
"""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

from finetune import recipe
from finetune.split import POOL, Project, TileXY
from predictions.models.by_dataset import ByDataset, sidecar
from training.hot_worker import recipe as training
from training.hot_worker.augment import Augment
from training.hot_worker.config import Config
from training.hot_worker.data import WindowedTiles, load_split, upsample
from training.hot_worker.loss import Loss
from training.hot_worker.windows import Ranges

LOG_EVERY = 50  # steps


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves the Generator's type unknown


def _windows(project: Project, tiles: list[TileXY], cfg: Config) -> WindowedTiles:
    """The training samples: windows around `tiles`, which see no other tile. The pool's split of the project's folder holds the pool in key order."""
    pool = sorted(tile for tile, _ in project.pool)
    row = {tile: i for i, tile in enumerate(pool)}
    indices = np.array(sorted(row[t] for t in tiles), np.intp)
    ranges = Ranges(shift=cfg.shift, min_side=cfg.min_side, max_side=cfg.max_side, max_angle=cfg.max_angle, mirror=cfg.mirror)
    windows = WindowedTiles(load_split(cfg, POOL).ds, indices, cfg, ranges, {}, None)
    if [(x, y) for _, x, y in windows.keys] != [pool[i] for i in indices]:
        raise SystemExit(f"{project.folder}: the rows of the pool are not the tiles of pool.json in key order")
    return windows


def finetune(model: ByDataset, project: Project, tiles: list[TileXY], out: Path, work: Path) -> Path:
    """Train the decoder of `model` (loaded) on `tiles` of the project's pool, and write it to `out/decoder.pt` with the model card and the watershed settings
    of the published model next to it, so that `ByDataset` reads them as for the published one. The losses go to `out/losses.json`. Returns the decoder's file."""
    device = model.device
    size = model.out_size
    cfg = Config(dataset=str(project.folder), work=work, out=out, img_size=size, context=None, device=str(device), procs=1)
    _seed(recipe.SEED)
    windows = _windows(project, tiles, cfg)
    sampler = RandomSampler(
        windows, replacement=True, num_samples=recipe.STEPS * recipe.BATCH_SIZE, generator=torch.Generator().manual_seed(recipe.SEED)
    )
    loader = DataLoader(
        windows, batch_size=recipe.BATCH_SIZE, sampler=sampler
    )  # in this process: the windows of a small pool are quick to make
    loss = Loss(training.LAMBDA_INTERIOR, training.LAMBDA_BORDER, training.LAMBDA_VECTOR).to(device)
    augment = Augment(device, compiled=False)
    decoder = model.decoder
    decoder.train()
    decoder.input_norms.eval()  # the normalisation of a ConvNeXt's maps keeps the statistics it was trained with
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=recipe.LEARNING_RATE, weight_decay=recipe.WEIGHT_DECAY)
    losses: list[float] = []
    started = time.time()
    for step, (images, targets, valid, _) in enumerate(loader, 1):
        x = augment(upsample(images.to(device), size))
        with torch.autocast(device.type, torch.bfloat16):
            xn = (x - model.mean) / model.std
            xs = xn if model.vit_size == size else F.interpolate(xn, size=(model.vit_size,) * 2, mode="bilinear", align_corners=False)
            logits = decoder(model.encode(xs), (size, size), xn)
        value = loss(logits.float(), targets.to(device).float() / 255, None, valid.to(device))
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # torch's Optimizer.step stub is partly unknown
        losses.append(value.item())
        if step % LOG_EVERY == 0:
            print(
                f"  step {step}/{recipe.STEPS}  loss {np.mean(losses[-LOG_EVERY:]):.4f}  {step * recipe.BATCH_SIZE / (time.time() - started):.1f} samples/s"
            )
    decoder.eval()
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "decoder.pt"
    torch.save(decoder.state_dict(), weights)
    (out / "config.json").write_text(json.dumps(model.card, indent=1) + "\n")
    (out / "postprocess.json").write_text(json.dumps(sidecar(model.weights, "postprocess.json"), indent=1) + "\n")
    (out / "losses.json").write_text(json.dumps({"tiles": len(tiles), "steps": recipe.STEPS, "loss": [round(v, 5) for v in losses]}) + "\n")
    return weights
