"""Fine-tune the output head (or with `recipe.WHOLE_DECODER` the whole decoder) of a published model on the start of a project's pool, and choose the step with the rest of the pool.

The samples are made as in training (`hot_worker.data.WindowedTiles`: windows shifted, zoomed and turned around a tile, seeing only the tiles that are
trained on, so no label of the rest of the pool or of the eval part), with the training's colour augmentation and loss. The loss includes a penalty
for moving the trained weights away from their published values.

The rest of the pool is the validation: its tiles as stored, without augmentation, before training, at early steps and every `recipe.VAL_EVERY` steps.
The decoder with the lowest validation loss is kept, and the fine-tune stops after `recipe.PATIENCE` regular validations without a new lowest or after
`recipe.STEPS` steps. A fine-tune on the whole pool has no validation left: it keeps the last step. The eval part is never seen here.

With `matched` (match.py), `recipe.MATCHED_SHARE` of each batch is windows of training tiles that look like the project, recoloured to it with
`recipe.RECOLOUR_MATCHED` and colour-augmented with `recipe.AUGMENT_MATCHED`.
"""

import json
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, RandomSampler

from finetune import recipe
from finetune.match import Recoloured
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


def pool_rows(project: Project, tiles: list[TileXY]) -> np.ndarray[tuple[int], np.dtype[np.intp]]:
    """The rows of `tiles` in the pool's split of the project's folder, which holds the pool in key order."""
    row = {tile: i for i, tile in enumerate(sorted(tile for tile, _ in project.pool))}
    return np.array(sorted(row[t] for t in tiles), np.intp)


def _windows(project: Project, tiles: list[TileXY], cfg: Config) -> WindowedTiles:
    """The training samples: windows around `tiles`, which see no other tile."""
    ranges = Ranges(shift=cfg.shift, min_side=cfg.min_side, max_side=cfg.max_side, max_angle=cfg.max_angle, mirror=cfg.mirror)
    windows = WindowedTiles(load_split(cfg, POOL).ds, pool_rows(project, tiles), cfg, ranges, {}, None)
    if sorted((x, y) for _, x, y in windows.keys) != sorted(tiles) or len(windows.keys) != len(tiles):
        raise SystemExit(f"{project.folder}: the rows of the pool are not the tiles of pool.json in key order")
    return windows


def _batches[T](samples: torch.utils.data.Dataset[T], size: int, seed: int) -> DataLoader[T]:
    """`recipe.STEPS` batches of `size` samples drawn with replacement, in this process: the windows of a small pool are quick to make."""
    sampler = RandomSampler(samples, replacement=True, num_samples=recipe.STEPS * size, generator=torch.Generator().manual_seed(seed))  # pyright: ignore[reportArgumentType]  # a map-style dataset has a length
    return DataLoader(samples, batch_size=size, sampler=sampler)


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


def trained_parameters(decoder: Decoder) -> tuple[list[torch.nn.Parameter], list[Tensor]]:
    """Freeze the decoder except its head (or nothing, with `recipe.WHOLE_DECODER`) and retain the original values of what is trained."""
    decoder.requires_grad_(recipe.WHOLE_DECODER)
    decoder.head.requires_grad_(True)
    parameters = [parameter for parameter in decoder.parameters() if parameter.requires_grad]
    return parameters, [parameter.detach().clone() for parameter in parameters]


def distance_to_base(parameters: Sequence[Tensor], base: Sequence[Tensor]) -> Tensor:
    """Sum of squared differences from the published weights and biases."""
    return torch.stack([(parameter - original).square().sum() for parameter, original in zip(parameters, base, strict=True)]).sum()


def validation_due(step: int) -> bool:
    return step in recipe.EARLY_VAL_STEPS or step % recipe.VAL_EVERY == 0


class Checkpoints:
    """Keep the first lowest-loss checkpoint and count regular checks since it."""

    def __init__(self) -> None:
        self.validations: list[tuple[int, float]] = []
        self.best: dict[str, Tensor] | None = None

    def add(self, step: int, value: float, decoder: Decoder) -> int:
        if not self.validations or value < min(v for _, v in self.validations):
            self.best = {k: v.detach().clone() for k, v in decoder.state_dict().items()}
        self.validations.append((step, value))
        return min(self.validations, key=lambda v: v[1])[0]

    def should_stop(self, step: int, chosen: int) -> bool:
        regular_since_best = sum(1 for s, _ in self.validations if s > chosen and s % recipe.VAL_EVERY == 0)
        return step % recipe.VAL_EVERY == 0 and regular_since_best >= recipe.PATIENCE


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


def finetune(
    model: ByDataset, project: Project, tiles: list[TileXY], val: list[TileXY], out: Path, work: Path, matched: Recoloured | None = None
) -> tuple[Path, int]:
    """Train the output head (or the whole decoder) of `model` (loaded) on `tiles` of the project's pool, choosing the step by the loss on `val` (the rest of the pool), and write it to
    `out/decoder.pt` with the model card and the watershed settings of the published model next to it, so that `ByDataset` reads them as for the published
    one. The losses go to `out/losses.json`. Returns the decoder's file and the step it is from (0: the published decoder)."""
    device = model.device
    size = model.out_size
    cfg = Config(dataset=str(project.folder), work=work, out=out, img_size=size, context=None, device=str(device), procs=1)
    _seed(recipe.SEED)
    windows = _windows(project, tiles, cfg)
    others = 0 if matched is None else round(recipe.BATCH_SIZE * recipe.MATCHED_SHARE)
    loader = _batches(windows, recipe.BATCH_SIZE - others, recipe.SEED)
    extra = iter(_batches(matched, others, recipe.SEED + 1)) if matched is not None else None
    val_loader = DataLoader(Tiles(windows.ds, pool_rows(project, val), cfg), batch_size=VAL_BATCH) if val else None
    loss = Loss(training.LAMBDA_INTERIOR, training.LAMBDA_BORDER, training.LAMBDA_VECTOR).to(device)
    augment = Augment(device, compiled=False)
    decoder = model.decoder
    parameters, base = trained_parameters(decoder)
    _train_mode(decoder)
    optimizer = torch.optim.AdamW(parameters, lr=recipe.LEARNING_RATE, weight_decay=recipe.WEIGHT_DECAY)
    losses: list[float] = []
    checkpoints = Checkpoints()
    if val_loader is not None:
        value = _validate(model, decoder, val_loader, loss)
        checkpoints.add(0, value, decoder)
        print(f"  step 0  val {value:.4f} (the published decoder)")
    started = time.time()
    for step, (images, targets, valid, _) in enumerate(loader, 1):
        x = augment(upsample(images.to(device), size))
        if extra is not None:
            more, more_targets, more_valid, _ = next(extra)
            more = upsample(more.to(device), size)
            x = torch.cat([x, augment(more) if recipe.AUGMENT_MATCHED else more])
            targets, valid = torch.cat([targets, more_targets]), torch.cat([valid, more_valid])
        value = loss(_logits(model, decoder, x), targets.to(device).float() / 255, None, valid.to(device))
        value = value + recipe.L2_TO_BASE * distance_to_base(parameters, base)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1)
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()  # pyright: ignore[reportUnknownMemberType]  # torch's Optimizer.step stub is partly unknown
        losses.append(value.item())
        if step % LOG_EVERY == 0:
            rate = step * recipe.BATCH_SIZE / (time.time() - started)
            print(f"  step {step}/{recipe.STEPS}  loss {np.mean(losses[-LOG_EVERY:]):.4f}  {rate:.1f} samples/s")
        if val_loader is not None and validation_due(step):
            value = _validate(model, decoder, val_loader, loss)
            chosen = checkpoints.add(step, value, decoder)
            print(f"  step {step}  val {value:.4f}  lowest at step {chosen}")
            if checkpoints.should_stop(step, chosen):
                print(f"  no new lowest validation loss for {recipe.PATIENCE} regular validations, stopping")
                break
    if checkpoints.best is not None:
        decoder.load_state_dict(checkpoints.best)
    chosen = min(checkpoints.validations, key=lambda v: v[1])[0] if checkpoints.validations else len(losses)
    print(f"  kept the decoder of step {chosen}" + ("" if checkpoints.validations else " (the last: no validation tiles left in the pool)"))
    decoder.eval()
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "decoder.pt"
    torch.save(decoder.state_dict(), weights)
    (out / "config.json").write_text(json.dumps(model.card, indent=1) + "\n")
    (out / "postprocess.json").write_text(json.dumps(sidecar(model.weights, "postprocess.json"), indent=1) + "\n")
    record = {
        "tiles": len(tiles),
        "val_tiles": len(val),
        "matched_tiles": 0 if matched is None else len(matched),
        "chosen_step": chosen,
        "loss": [round(v, 5) for v in losses],
        "val_loss": [[s, round(v, 5)] for s, v in checkpoints.validations],
    }
    (out / "losses.json").write_text(json.dumps(record) + "\n")
    return weights, chosen
