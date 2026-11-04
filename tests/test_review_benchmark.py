from pipeline.review.benchmark import average_precision, benchmark
from pipeline.review.schema import FindingHead, Vote


def finding(n: int, score: float) -> FindingHead:
    return FindingHead(
        id=f"v1.0/shift-1-{n}",
        kind="shift",
        action="none",
        project=1,
        tile_x=0,
        tile_y=0,
        osm_id=n,
        before_wkt="POLYGON ((0 0, 1 0, 1 1, 0 0))",
        after_wkt=None,
        source_version="v1.0",
        score=score,
        data={},
    )


def vote(n: int, verdict: str, user: str = "a") -> Vote:
    return Vote.model_validate({"finding_id": f"v1.0/shift-1-{n}", "user": user, "verdict": verdict, "at": f"2026-01-01T00:00:0{n}"})


def test_average_precision():
    assert average_precision([True, True, False]) == 1.0
    assert average_precision([False, True]) == 0.5


def test_benchmark_counts_decided_findings_only():
    findings = [finding(1, 0.9), finding(2, 0.7), finding(3, 0.3), finding(4, 0.2), finding(5, 0.1)]
    votes = [vote(1, "apply"), vote(2, "original"), vote(3, "apply"), vote(4, "unsure"), vote(5, "apply"), vote(5, "original", "b")]
    (stats,) = benchmark(findings, votes)
    assert (stats.decided, stats.hits) == (3, 2)  # 4 is unsure and 5 is disputed: both are open
    assert stats.bands[0][2:] == (1, 1) and stats.bands[1][2:] == (1, 0) and stats.bands[2][2:] == (1, 1)
