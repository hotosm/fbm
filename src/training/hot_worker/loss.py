"""The loss: soft BCE + dice for the interior, squared error for the vector.

Two things can be given besides the logits and the targets. `valid` (B, 2, H, W) is the share of a pixel in the interior and
vector loss: 1 where the target is known, 0 where it is not (outside the tiles of a window, see `windows`). `weights` (B, 2) scales the
interior and vector loss of each sample: a project that is over-represented counts less (see `weights`). The weighted
terms are divided by the sum of the weights, not by the number of pixels, so the loss is a weighted mean: it keeps the scale of
an unweighted loss (the training loss can be compared with the validation loss) and the step size does not depend on how many
tiles of down-weighted projects a batch happens to hold. Without weights every pixel and sample counts the same.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Loss(nn.Module):
    weights: Tensor  # (2,) interior, vector; a buffer, so it moves with the module to the device

    def __init__(self, interior: float = 1.0, vector: float = 4.0, smooth: float = 1.0) -> None:
        super().__init__()
        self.register_buffer("weights", torch.tensor([interior, vector]))
        self.smooth = smooth

    def soft(self, logits: Tensor, target: Tensor, weight: Tensor | None = None, valid: Tensor | None = None) -> Tensor:
        """BCE + dice on a soft target: a prediction that is close still scores. `logits` and `target` are (B, 1, H, W), `weight` (B,).

        There is no pos_weight: it moves the BCE optimum for a target t from p = t to p = wt / (wt + 1 - t), which
        bends a soft target (t = .5 gives .78 at w = 3.5). The sparsity is left to the dice.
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
        """The two losses (interior, vector) before their weights, to see their magnitudes. `logits` and `target` (B, 3, H, W): the
        interior, then the x and y of the vector."""
        w = [None, None] if weights is None else [weights[:, 0], weights[:, 1]]
        v = [None, None] if valid is None else [valid[:, 0:1], valid[:, 1:2]]
        interior = self.soft(logits[:, 0:1], target[:, 0:1], w[0], v[0]).reshape(1)
        vector = self.vector(logits[:, 1:3], target[:, 1:3], w[1], v[1]).reshape(1)
        return torch.cat([interior, vector])

    def weighted(self, parts: Tensor) -> Tensor:
        """The loss from its two `parts`."""
        return (parts * self.weights).sum()

    def forward(self, logits: Tensor, target: Tensor, weights: Tensor | None = None, valid: Tensor | None = None) -> Tensor:
        return self.weighted(self.parts(logits, target, weights, valid))
