"""Merge the patches of a result list that touch into one result: a pool covers several neighbouring patches, and it should be one card."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from vector_search.constants import GRID


@dataclass
class Group:
    tile: int  # position in the index's tile list
    cells: list[tuple[int, int]]  # (patch row, patch column), best first
    logits: list[float]  # of those patches
    best: tuple[int, int]
    score: float  # of the best patch
    mean: float  # of all its patches


def group(rows: NDArray[np.int64], scores: NDArray[np.float32], limit_cells: int = 24) -> list[Group]:
    """`rows` are global patch rows (tile * GRID^2 + patch row * GRID + patch column) with their scores. Patches of the same tile whose
    cells touch (also diagonally) form a group. Groups come best score first."""
    per = GRID * GRID
    tile = rows // per
    local = rows % per
    by_cell: dict[tuple[int, int, int], float] = {}
    for t, loc, s in zip(tile.tolist(), local.tolist(), scores.tolist(), strict=True):
        by_cell[(t, loc // GRID, loc % GRID)] = s
    seen: set[tuple[int, int, int]] = set()
    out: list[Group] = []
    for start in sorted(by_cell, key=lambda c: -by_cell[c]):
        if start in seen:
            continue
        stack: list[tuple[int, int, int]] = [start]
        members: list[tuple[int, int, int]] = []
        seen.add(start)
        while stack:
            t, r, c = stack.pop()
            members.append((t, r, c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    n = (t, r + dr, c + dc)
                    if n in by_cell and n not in seen:
                        seen.add(n)
                        stack.append(n)
        members.sort(key=lambda m: -by_cell[m])
        vals = [by_cell[m] for m in members]
        out.append(
            Group(
                start[0],
                [(r, c) for _, r, c in members[:limit_cells]],
                vals[:limit_cells],
                (members[0][1], members[0][2]),
                vals[0],
                float(np.mean(vals)),
            )
        )
    out.sort(key=lambda g: -g.score)
    return out
