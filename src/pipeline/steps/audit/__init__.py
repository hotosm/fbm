"""The label audit: finds where the labels of a tile are probably wrong, and how much training should trust the pixels there.

Six detectors (`ghost`, `hallucination`, `shift`, `shedding`, `merging`, `geometry`) compare the labels of a tile with the buildings that
four models predict for it (`common`). Each issue has a raw score, which `calibrate` turns into the probability that the labels there are
unreliable (fitted to reviews, `scripts/fit_votes.py`). `weights` turns the issues into the areas of `pipeline.ignore`, and `run` runs it all
over a dataset version. The scripts in `scripts/` (run, show, evaluate, inject, scores, fit_votes, loss_correlation) are the tools to
look at, test and recalibrate it.
"""
