"""How well each step's score predicts the reviewers: the findings they decided, by kind. A finding that was accepted is a hit, one that was kept as it is a miss.

Only the findings that were reviewed count, and the reviewers go through the surest first, so this is the precision among what a step ranks highest.
It says nothing about what a step misses.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise

from .schema import Finding, FindingHead, Vote, decide

TOP = (20, 50, 100)  # precision of the highest scores
BANDS = (0.0, 0.5, 0.8, 1.01)  # score bands: below 0.5, 0.5 to 0.8, 0.8 and above


@dataclass(frozen=True)
class Stats:
    kind: str
    decided: int
    hits: int
    average_precision: float  # 1.0 when every hit scores above every miss
    top: dict[int, float | None]  # precision of the k highest scores; None when fewer than k were decided
    bands: list[tuple[float, float, int, int]]  # (from, to, decided, hits)


def precision(hits: list[bool]) -> float:
    return sum(hits) / len(hits)


def average_precision(by_score: list[bool]) -> float:
    found = 0
    total = 0.0
    for rank, hit in enumerate(by_score, 1):
        if hit:
            found += 1
            total += found / rank
    return total / found if found else 0.0


def benchmark(findings: Iterable[Finding | FindingHead], votes: Iterable[Vote]) -> list[Stats]:
    decisions = decide(votes)
    by_kind: defaultdict[str, list[tuple[float, bool]]] = defaultdict(list)
    for f in findings:
        decision = decisions.get(f.id)
        if decision is not None and decision.outcome != "open":
            by_kind[f.kind].append((f.score, decision.outcome == "apply"))
    out: list[Stats] = []
    for kind, scored in sorted(by_kind.items()):
        scored.sort(key=lambda s: -s[0])
        hits = [hit for _, hit in scored]
        bands = [
            (low, high, len(inside := [hit for score, hit in scored if low <= score < high]), sum(inside)) for low, high in pairwise(BANDS)
        ]
        out.append(
            Stats(
                kind,
                len(hits),
                sum(hits),
                average_precision(hits),
                {k: precision(hits[:k]) if len(hits) >= k else None for k in TOP},
                bands,
            )
        )
    return out


def report(stats: list[Stats]) -> str:
    lines = ["kind            decided  right  avg.prec  " + "  ".join(f"top{k}" for k in TOP) + "   by score (decided, right)"]
    for s in stats:
        top = "  ".join(f"{'-' if p is None else f'{p:.0%}':>5}" for p in s.top.values())
        bands = "  ".join(f"{low:.1f}-{min(high, 1.0):.1f}: {n}, {h}" for low, high, n, h in s.bands)
        lines.append(f"{s.kind:<15} {s.decided:>7}  {s.hits:>5}  {s.average_precision:>8.2f}  {top}   {bands}")
    return "\n".join(lines)
