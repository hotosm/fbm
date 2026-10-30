"""Ghost, second version: the mean of the outline detector (`ghost`) and the building channel one (`ghost_channels`).

Each sees a missing label differently: the outlines are what a model decided is a building, with a clean shape and an area at which it
was sure; the channel is what the models see before they decide, so it finds a building that only one model outlines, or that two outlines
cut in halves, and also what the outlines leave out as too small. A finding of one that the other has too (they share `MATCH` of the smaller
area) counts with the mean of the two confidences; one that only one finds with half of its own. The area is the one of the outline detector
when both find it (a clean shape), else the one that found it.
"""

# pyright: basic
from dataclasses import replace

from . import ghost, ghost_channels
from .common import AuditTile, Issue

MATCH = 0.4  # of the smaller of the two areas, for two findings to be the same


def detect(tile: AuditTile) -> list[Issue]:
    outlines, channels = ghost.detect(tile), ghost_channels.detect(tile)
    out: list[Issue] = []
    used: set[int] = set()
    for a in outlines:
        match = [
            (j, b)
            for j, b in enumerate(channels)
            if j not in used and a.area.intersection(b.area).area / max(min(a.area.area, b.area.area), 1e-9) >= MATCH
        ]
        if match:
            j, b = max(match, key=lambda m: m[1].confidence)
            used.add(j)
            out.append(replace(a, confidence=(a.confidence + b.confidence) / 2, detail={**a.detail, "channel": b.confidence}))
        else:
            out.append(replace(a, confidence=a.confidence / 2, detail={**a.detail, "channel": 0.0}))
    out += [replace(b, confidence=b.confidence / 2, detail={**b.detail, "channel": b.confidence}) for j, b in enumerate(channels) if j not in used]
    return out
