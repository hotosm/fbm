"""The loss: soft BCE + dice for the interior and the border, squared error for the vector.

Two things can be given besides the logits and the targets. `valid` (B, 3, H, W) is the share of a pixel in the interior, border and
vector loss: 1 where the target is known, 0 where it is not (outside the tiles of a window, see `windows`), and in between where the
labels are doubtful (an ignore area). `weights` (B, 3) scales the
interior, border and vector loss of each sample: a project that is over-represented counts less (see `weights`). The weighted
terms are divided by the sum of the weights, not by the number of pixels, so the loss is a weighted mean: it keeps the scale of
an unweighted loss (the training loss can be compared with the validation loss) and the step size does not depend on how many
tiles of down-weighted projects a batch happens to hold. Without weights every pixel and sample counts the same.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Loss(nn.Module):
    weights: Tensor  # (3,) interior, border, vector; a buffer, so it moves with the module to the device

    def __init__(self, interior: float = 1.0, border: float = 2.0, vector: float = 4.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("weights", torch.tensor([interior, border, vector]))
        self.smooth = smooth

    def soft(self, logits: Tensor, target: Tensor, weight: Tensor | None = None, valid: Tensor | None = None) -> Tensor:
        """BCE + dice on a soft target, which is a tent (1 on the outline, falling linearly to 0): a prediction that is
        close still scores. `logits` and `target` are (B, 1, H, W), `weight` (B,).

        There is no pos_weight: it moves the BCE optimum for a target t from p = t to p = wt / (wt + 1 - t), which
        bends the tent (t = .5 gives .78 at w = 3.5). The sparsity is left to the dice.
        """
        valid = torch.ones_like(logits) if valid is None else valid
        scale = valid if weight is None else valid * weight.view(-1, 1, 1, 1)  # a pixel's share of the loss
        prob = torch.sigmoid(logits)
        bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * scale).sum() / scale.sum().clamp(min=1e-6)
        overlap = (prob * target * scale).sum((0, 2, 3))
        dice = (2 * overlap + self.smooth) / ((prob * scale).sum((0, 2, 3)) + (target * scale).sum((0, 2, 3)) + self.smooth)
        return bce + 1 - dice

    def vector(self, logits: Tensor, target: Tensor, weight: Tensor | None = None, valid: Tensor | None = None) -> Tensor:
        """Squared error of the predicted unit vector, where the target has one. Outside buildings the target is 0."""
        want = target * 2 - 1
        got = torch.sigmoid(logits) * 2 - 1
        inside = (want.square().sum(1, keepdim=True) > 0.25).float()
        if valid is not None:
            inside = inside * valid
        if weight is not None:
            inside = inside * weight.view(-1, 1, 1, 1)
        error = (got - want).square().sum(1, keepdim=True) * inside
        return error.sum() / inside.sum().clamp(min=1e-6)

    def parts(self, logits: Tensor, target: Tensor, weights: Tensor | None = None, valid: Tensor | None = None) -> Tensor:
        """The three losses (interior, border, vector) before their weights, to see their magnitudes."""
        w = [None, None, None] if weights is None else [weights[:, 0], weights[:, 1], weights[:, 2]]
        v = [None, None, None] if valid is None else [valid[:, 0:1], valid[:, 1:2], valid[:, 2:3]]
        interior = self.soft(logits[:, 0:1], target[:, 0:1], w[0], v[0]).reshape(1)
        border = self.soft(logits[:, 1:2], target[:, 1:2], w[1], v[1]).reshape(1)
        vector = self.vector(logits[:, 2:4], target[:, 2:4], w[2], v[2]).reshape(1)
        return torch.cat([interior, border, vector])

    def weighted(self, parts: Tensor) -> Tensor:
        """The loss from its three `parts`."""
        return (parts * self.weights).sum()

    def forward(self, logits: Tensor, target: Tensor, weights: Tensor | None = None, valid: Tensor | None = None) -> Tensor:
        return self.weighted(self.parts(logits, target, weights, valid))
