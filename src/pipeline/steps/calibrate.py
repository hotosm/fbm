"""Turn the raw score of a detector into a confidence: the probability that the label at that spot is unreliable.

"Unreliable" is what the reviews of the audit's first rounds call a real problem (yes) or a case where not even a person can tell who is right
(cannot tell): either way the label is bad training data. The curve is a logistic in the raw score, fitted to the reviews of the
projects with sharp imagery (`A` and `B` below). 364 reviews, 84% of them unreliable: a raw score of 0.2 gives
0.57, 0.5 gives 0.79 and 0.8 gives 0.91. Left out one project at a time it ranks issues with an AUC of 0.72 and beats always answering with the
mean (Brier 0.123 against 0.138). One curve for all kinds: a curve of its own for each was no better. The reviews are of issues that were
already flagged (and, in the second round, of the highest scoring ones), so the curve says little about issues with a raw score under about 0.15.
"""

import math

A, B = 3.347, -0.4076  # confidence = 1 / (1 + exp(-(A * raw + B)))


def confidence(raw: float) -> float:
    """The probability that the labels at a spot are unreliable, from the raw score of a detector."""
    return 1 / (1 + math.exp(-(A * raw + B)))
