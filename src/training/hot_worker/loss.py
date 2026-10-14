"""The loss: soft BCE + dice for the interior and the border, squared error for the vector."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Loss(nn.Module):
    weights: Tensor  # (3,) interior, border, vector; a buffer, so it moves with the module to the device

    def __init__(
        self,
        interior: float = 1.0,
        border: float = 2.0,
        vector: float = 4.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.register_buffer("weights", torch.tensor([interior, border, vector]))
        self.smooth = smooth

    def soft(self, logits: Tensor, target: Tensor) -> Tensor:
        """BCE + dice on a soft target, which is a tent (1 on the outline, falling linearly to 0): a prediction that is
        close still scores.

        There is no pos_weight: it moves the BCE optimum for a target t from p = t to p = wt / (wt + 1 - t), which
        bends the tent (t = .5 gives .78 at w = 3.5). The sparsity is left to the dice.
        """
        prob = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits, target)
        overlap = (prob * target).sum((0, 2, 3))
        dice = (2 * overlap + self.smooth) / (prob.sum((0, 2, 3)) + target.sum((0, 2, 3)) + self.smooth)
        return bce + 1 - dice

    def vector(self, logits: Tensor, target: Tensor) -> Tensor:
        """Squared error of the predicted unit vector, where the target has one. Outside buildings the target is 0."""
        want = target * 2 - 1
        got = torch.sigmoid(logits) * 2 - 1
        inside = (want.square().sum(1, keepdim=True) > 0.25).float()
        return ((got - want).square().sum(1, keepdim=True) * inside).sum() / inside.sum().clamp(min=1)

    def parts(self, logits: Tensor, target: Tensor) -> Tensor:
        """The three losses (interior, border, vector) before their weights, to see their magnitudes."""
        interior = self.soft(logits[:, 0:1], target[:, 0:1]).reshape(1)
        border = self.soft(logits[:, 1:2], target[:, 1:2]).reshape(1)
        vector = self.vector(logits[:, 2:4], target[:, 2:4]).reshape(1)
        return torch.cat([interior, border, vector])

    def weighted(self, parts: Tensor) -> Tensor:
        """The loss from its three `parts`."""
        return (parts * self.weights).sum()

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        return self.weighted(self.parts(logits, target))
