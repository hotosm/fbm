"""Cell step: keep the copy whose labels match its own image best, as the tile IoU against the model's buildings.

The copies are mostly the same OSM buildings on different imagery, so the label count rarely tells them apart. A copy
without labels scores 1.0 only when the model sees no building either (unlike `align_shift`'s confidence, which is 1.0 for
any empty tile). Ties go to the copy with more labels, then the lower project_id. `info` has `iou` and `labels` per copy.
"""

from inference.filter import tile_iou
from pipeline.base import CellResult
from pipeline.dataset import label_mask
from pipeline.layout import Tile
from pipeline.predictions import PredictionSet


class BestCopy:
    """Cell step: keeps the copy that agrees best with the buildings of `predictions` (see the module docstring)."""

    def __init__(self, predictions: PredictionSet):
        self.predictions = predictions

    def model_iou(self, tile: Tile) -> float:
        return tile_iou(self.predictions.mask(tile.meta), label_mask(tile.buildings, tile.meta))

    def __call__(self, tiles: list[Tile]) -> CellResult:
        info = {t.meta.key: {"iou": self.model_iou(t), "labels": len(t.buildings)} for t in tiles}
        return CellResult(keep=[max(info, key=lambda k: (info[k]["iou"], info[k]["labels"], -k[0]))], info=info)
