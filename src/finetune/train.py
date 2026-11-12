"""Fine-tune the decoder of a published model on the start of a project's pool, and choose the step with the rest of the pool.

The samples are made as in training (`hot_worker.data.WindowedTiles`: windows shifted, zoomed and turned around a tile, seeing only the tiles that are
trained on, so no label of the rest of the pool or of the eval part), with the training's colour augmentation and loss. The encoder is frozen.

The rest of the pool is the validation: its tiles as stored, without augmentation, every `recipe.VAL_EVERY` steps and before the first, so the published
decoder is a candidate too. The decoder with the lowest validation loss is kept, and the fine-tune stops after `recipe.PATIENCE` validations without a new
lowest or after `recipe.STEPS` steps. A fine-tune on the whole pool has no validation left: it keeps the last step. The eval part is never seen here.
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, RandomSampler

from finetune import recipe
from finetune.split import POOL, Project, TileXY
from predictions.models.by_dataset import ByDataset, sidecar
from training.hot_worker import recipe as training
from training.hot_worker.augment import Augment
from training.hot_worker.config import Config
from training.hot_worker.data import Tiles, WindowedTiles, load_split, upsample
from training.hot_worker.loss import Loss
from training.hot_worker.model import Decoder
from training.hot_worker.windows import Ranges

LOG_EVERY = 50  # steps
VAL_BATCH = 16  # tiles


def _seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # pyright: ignore[reportUnknownMemberType]  # torch's stub leaves the Generator's type unknown


def _rows(project: Project, tiles: list[TileXY]) -> np.ndarray[tuple[int], np.dtype[np.intp]]:
    """The rows of `tiles` in the pool's split of the project's folder, which holds the pool in key order."""
    row = {tile: i for i, tile in enumerate(sorted(tile for tile, _ in project.pool))}
    return np.array(sorted(row[t] for t in tiles), np.intp)


def _windows(project: Project, tiles: list[TileXY], cfg: Config) -> WindowedTiles:
    """The training samples: windows around `tiles`, which see no other tile."""
    ranges = Ranges(shift=cfg.shift, min_side=cfg.min_side, max_side=cfg.max_side, max_angle=cfg.max_angle, mirror=cfg.mirror)
    windows = WindowedTiles(load_split(cfg, POOL).ds, _rows(project, tiles), cfg, ranges, {}, None)
    if sorted((x, y) for _, x, y in windows.keys) != sorted(tiles) or len(windows.keys) != len(tiles):
        raise SystemExit(f"{project.folder}: the rows of the pool are not the tiles of pool.json in key order")
    return windows


def _logits(model: ByDataset, decoder: Decoder, x: Tensor) -> Tensor:
    """The decoder's logits for images `x` (B, 3, S, S) in [0, 1], as `ByDataset.predict` makes them."""
    size = model.out_size
    with torch.autocast(model.device.type, torch.bfloat16):
        xn = (x - model.mean) / model.std
        xs = xn if model.vit_size == size else F.interpolate(xn, size=(model.vit_size,) * 2, mode="bilinear", align_corners=False)
        return decoder(model.encode(xs), (size, size), xn).float()


def lr_at(step: int) -> float:
    """The learning rate of optimizer step `step` (from 0): a linear warmup to `recipe.LEARNING_RATE`, then a cosine decay to `recipe.MIN_LR` at `recipe.STEPS`."""
    if step < recipe.WARMUP_STEPS:
        return recipe.LEARNING_RATE * (0.01 + 0.99 * step / recipe.WARMUP_STEPS)
    done = min(1.0, (step - recipe.WARMUP_STEPS) / max(1, recipe.STEPS - recipe.WARMUP_STEPS))
    return recipe.MIN_LR + (recipe.LEARNING_RATE - recipe.MIN_LR) * 0.5 * (1 + math.cos(math.pi * done))


def _train_mode(decoder: Decoder) -> None:
    decoder.train()
    decoder.input_norms.eval()  # the normalisation of a ConvNeXt's maps keeps the statistics it was trained with


@torch.no_grad()
def _validate(model: ByDataset, decoder: Decoder, loader: DataLoader[tuple[Tensor, Tensor]], loss: Loss) -> float:
    """The loss on the validation tiles, a mean over the tiles."""
    decoder.eval()
    total, count = 0.0, 0
    for images, targets in loader:
        logits = _logits(model, decoder, upsample(images.to(model.device), model.out_size))
        total += loss(logits, targets.to(model.device).float() / 255).item() * len(images)
        count += len(images)
    _train_mode(decoder)
    return total / count


def finetune(model: ByDataset, project: Project, tiles: list[TileXY], val: list[TileXY], out: Path, work: Path) -> tuple[Path, int]:
    """Train the decoder of `model` (loaded) on `tiles` of the project's pool, choosing the step by the loss on `val` (the rest of the pool), and write it to
    `out/decoder.pt` with the model card and the watershed settings of the published model next to it, so that `ByDataset` reads them as for the published
    one. The losses go to `out/losses.json`. Returns the decoder's file and the step it is from (0: the published decoder)."""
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
    val_loader = DataLoader(Tiles(windows.ds, _rows(project, val), cfg), batch_size=VAL_BATCH) if val else None
    loss = Loss(training.LAMBDA_INTERIOR, training.LAMBDA_BORDER, training.LAMBDA_VECTOR).to(device)
    augment = Augment(device, compiled=False)
    decoder = model.decoder
    _train_mode(decoder)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=recipe.LEARNING_RATE, weight_decay=recipe.WEIGHT_DECAY)
    losses: list[float] = []
    validations: list[tuple[int, float]] = []  # (step, loss)
    best: dict[str, Tensor] | None = None
    if val_loader is not None:
        validations.append((0, _validate(model, decoder, val_loader, loss)))
        best = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
        print(f"  step 0  val {validations[-1][1]:.4f} (the published decoder)")
    started = time.time()
    for step, (images, targets, valid, _) in enumerate(loader, 1):
        x = augment(upsample(images.to(device), size))
        value = loss(_logits(model, decoder, x), targets.to(device).float() / 255, None, valid.to(device))
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # torch's Optimizer.step stub is partly unknown
        losses.append(value.item())
        if step % LOG_EVERY == 0:
            rate = step * recipe.BATCH_SIZE / (time.time() - started)
            print(f"  step {step}/{recipe.STEPS}  loss {np.mean(losses[-LOG_EVERY:]):.4f}  {rate:.1f} samples/s")
        if val_loader is not None and step % recipe.VAL_EVERY == 0:
            value = _validate(model, decoder, val_loader, loss)
            if value < min(v for _, v in validations):
                best = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
            validations.append((step, value))
            chosen = min(validations, key=lambda v: v[1])[0]  # the first lowest
            print(f"  step {step}  val {value:.4f}  lowest at step {chosen}")
            if (step - chosen) // recipe.VAL_EVERY >= recipe.PATIENCE:
                print(f"  no new lowest validation loss for {recipe.PATIENCE} validations, stopping")
                break
    if best is not None:
        decoder.load_state_dict(best)
    chosen = min(validations, key=lambda v: v[1])[0] if validations else len(losses)
    print(f"  kept the decoder of step {chosen}" + ("" if validations else " (the last: no validation tiles left in the pool)"))
    decoder.eval()
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "decoder.pt"
    torch.save(decoder.state_dict(), weights)
    (out / "config.json").write_text(json.dumps(model.card, indent=1) + "\n")
    (out / "postprocess.json").write_text(json.dumps(sidecar(model.weights, "postprocess.json"), indent=1) + "\n")
    record = {
        "tiles": len(tiles),
        "val_tiles": len(val),
        "chosen_step": chosen,
        "loss": [round(v, 5) for v in losses],
        "val_loss": [[s, round(v, 5)] for s, v in validations],
    }
    (out / "losses.json").write_text(json.dumps(record) + "\n")
    return weights, chosen
