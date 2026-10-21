"""Python mirror of rust/src/lib.rs: what the modules share."""

import numpy as np


def interior(maps: np.ndarray) -> np.ndarray:
    """The interior probability, the score the polygons get, of uint8 maps [4, h, w]"""
    return maps[0].astype(np.float32) / np.float32(255)
