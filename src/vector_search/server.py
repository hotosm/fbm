"""The search service the map-inspector's Search mode talks to. It keeps nothing about its users: every request carries the marked patches.

    uv run --group search python -m vector_search.server --index INDEX_DIR [--host 127.0.0.1] [--port 8765] [--ssl-keyfile K --ssl-certfile C]

    VECTOR_CORS_ORIGINS  comma-separated origins allowed to call it (default: the local dev server), e.g. https://hot-map.heimdal.dev

It serves plain http or, with a key and certificate, https; a page served over https can only call an https service, except for
localhost, which browsers treat as secure.
"""

import argparse
import asyncio
import os
import time
from pathlib import Path
from typing import Literal, TypedDict

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from vector_search.group import Group, group
from vector_search.index import PatchId, PatchIndex


class GroupResult(TypedDict):
    project: int
    x: int
    y: int
    cells: list[list[int]]  # (patch row, patch column), best first
    cell_scores: list[float]
    best: list[int]
    score: float
    logit: float
    mean_logit: float
    osm_id: int  # of the building under the best patch, 0 for none
    label_cover: float


class Took(TypedDict):
    fit: int  # ms
    score: int
    total: int


class SearchResponse(TypedDict):
    groups: list[GroupResult]
    took_ms: Took


class PatchModel(BaseModel):
    project: int
    x: int
    y: int
    row: int = Field(ge=0, lt=32)
    col: int = Field(ge=0, lt=32)


class SearchRequest(BaseModel):
    positives: list[PatchModel]
    negatives: list[PatchModel] = []
    k: int = Field(default=40, ge=1, le=400)  # groups to return
    exclude_marked: bool = True  # the marked patches themselves are not results
    labels: Literal["all", "labeled", "unlabeled"] = "all"  # match only patches under a label of the index's dataset, under none, or all
    hide_neighbours: bool = True  # nor is anything touching them: the rest of the object that was marked


def near_marked(g: Group, marked: set[tuple[int, int, int]], reach: int = 2) -> bool:
    """Does the group have a patch within `reach` patches of a marked one (in the same tile)?"""
    return any((g.tile, r + dr, c + dc) in marked for r, c in g.cells for dr in range(-reach, reach + 1) for dc in range(-reach, reach + 1))


def create_app(index: PatchIndex, cors: list[str]) -> FastAPI:
    app = FastAPI(title="HOT vector search")
    app.add_middleware(CORSMiddleware, allow_origins=cors, allow_methods=["*"], allow_headers=["*"], max_age=600)

    def rows_of(items: list[PatchModel]) -> NDArray[np.int64]:
        try:
            return np.array([index.row(PatchId(p.project, p.x, p.y, p.row, p.col)) for p in items], np.int64)
        except KeyError as e:
            raise HTTPException(404, str(e)) from e

    @app.get("/api/meta")
    def meta() -> dict[str, object]:
        return {
            **index.meta,
            "labels": index.labeled is not None,
            "coarse": index.coarse is not None,
            "device": index.device,
        }

    @app.post("/api/search")
    async def search(req: SearchRequest) -> SearchResponse:
        if not req.positives:
            raise HTTPException(400, "mark at least one positive patch")
        pos, neg = rows_of(req.positives), rows_of(req.negatives)
        if req.labels != "all" and index.labeled is None:
            raise HTTPException(400, "this index has no label raster (python -m vector_search.labels)")

        def work() -> SearchResponse:
            t0 = time.perf_counter()
            w, b = index.fit(pos, neg)
            t1 = time.perf_counter()
            exclude = np.concatenate([pos, neg]) if req.exclude_marked else None
            marked = {(int(r) // 1024, (int(r) % 1024) // 32, int(r) % 32) for r in np.concatenate([pos, neg])}
            rows, logits = index.top(w, b, exclude=exclude, labels=req.labels)
            t2 = time.perf_counter()
            groups = group(rows, logits)
            if req.hide_neighbours:
                groups = [g for g in groups if not near_marked(g, marked)]
            out: list[GroupResult] = []
            for g in groups[: req.k]:
                t = index.tiles[g.tile]
                osm_id, cover = index.building_at(g.tile * 1024 + g.best[0] * 32 + g.best[1])
                out.append(
                    {
                        "project": int(t[0]),
                        "x": int(t[1]),
                        "y": int(t[2]),
                        "cells": [list(c) for c in g.cells],
                        "cell_scores": [float(1 / (1 + np.exp(-v))) for v in g.logits],
                        "best": list(g.best),
                        "score": float(1 / (1 + np.exp(-g.score))),
                        "logit": g.score,
                        "mean_logit": g.mean,
                        "osm_id": osm_id,
                        "label_cover": cover,
                    }
                )
            took: Took = {"fit": round((t1 - t0) * 1000), "score": round((t2 - t1) * 1000), "total": round((time.perf_counter() - t0) * 1000)}
            return {"groups": out, "took_ms": took}

        return await asyncio.get_running_loop().run_in_executor(index.worker, work)

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--ssl-keyfile")
    ap.add_argument("--ssl-certfile")
    a = ap.parse_args()
    index = PatchIndex(a.index)
    if index.coarse is not None:
        index.worker.submit(index.warm).result()
    cors = [o.strip() for o in os.environ.get("VECTOR_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
    app = create_app(index, cors)
    uvicorn.run(app, host=a.host, port=a.port, ssl_keyfile=a.ssl_keyfile, ssl_certfile=a.ssl_certfile)


if __name__ == "__main__":
    main()
