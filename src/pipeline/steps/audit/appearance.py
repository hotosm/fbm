"""What the image says that the models' buildings do not: whether the area is vegetation, how compact a shape is, and how strong the edge is
between two shapes. The votes on the audit's issues found these to be what separates false alarms from real problems: a tree over a roof
(the issue is green), a roof that is dark on one side (a merged label that is one compact shape, with no edge between the parts), and
two labels with a clear edge between them (separate buildings, not one that was cut in two).
"""

# pyright: basic
import cv2
import numpy as np
from shapely.geometry.base import BaseGeometry

from .common import clamp, raster


def green_share(image: np.ndarray | None, area: BaseGeometry) -> float:
    """The share of the pixels of `area` that are vegetation: green hue with some colour and light (opencv hue 35 to 90 of 180)."""
    if image is None:
        return 0.0
    mask = raster(area, 0, 0, 256, 256) > 0
    if mask.sum() < 4:
        return 0.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[mask]
    return float(np.mean((hsv[:, 0] > 35) & (hsv[:, 0] < 90) & (hsv[:, 1] > 50) & (hsv[:, 2] > 40)))


def vegetation_factor(green: float) -> float:
    """1 for an area with no vegetation, 0.5 from a quarter of it on: the models and the labels disagree about what is under a tree."""
    return 1.0 - 0.5 * clamp((green - 0.03) / 0.25)


def solidity(g: BaseGeometry) -> float:
    """The area over the area of the convex hull: 1 for a convex shape, less for an L, a U or a thin bridge."""
    hull = g.convex_hull.area
    return float(g.area / hull) if hull else 1.0


def seam_edge(image: np.ndarray | None, a: BaseGeometry, b: BaseGeometry) -> float | None:
    """The edge strength between two shapes (the mean gradient within 2 px of both) in units of the tile's median gradient; None when the
    shapes are further apart than that (a clear gap) or there is no image."""
    if image is None:
        return None
    seam = raster(a.buffer(2.0).intersection(b.buffer(2.0)), 0, 0, 256, 256) > 0
    if seam.sum() < 4:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float64)
    magnitude = np.hypot(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))
    return float(magnitude[seam].mean() / (np.median(magnitude) + 1e-6))
