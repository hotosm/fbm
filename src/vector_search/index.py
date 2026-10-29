"""The patch index: the vectors of `embed`, a coarse copy of them that fits in memory, and a search that fits a linear probe to the
positive and negative patches and scores every patch with it.

The score is the logit of a logistic regression (with the probability next to it). It is computed in two steps: all patches against a
128-dimensional int8 copy (PCA of the unit vectors) for the best few tens of thousands, then those again with the full vectors.
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from vector_search.constants import DIM, GRID

PER = GRID * GRID
COARSE_DIM = 128
CANDIDATES = 2000  # patches that the coarse pass hands on to the exact one; the top 200 are the same as an exact scan from 1,000 up, and each one costs a read from disk
BACKGROUND = 6000  # random patches that stand in as weak negatives, so a search with positives only still has something to learn against
CHUNK = 1 << 20
CPU_CHUNK = 4096  # rows scored at a time on the CPU: the block and its float copy stay in the cache, which makes the int8 conversion 4x faster than with CHUNK
SAMPLE = 500_000  # scores looked at to find the cut-off for the best ones on the CPU
LABEL_MIN = 128  # a patch counts as labelled when a label covers at least this much of it (of 255)
READERS = 16  # threads reading scattered vectors from disk


def key_of(project: NDArray[np.integer] | int, x: NDArray[np.integer] | int, y: NDArray[np.integer] | int) -> NDArray[np.int64]:
    """One int64 for a tile key; the keys of the index sort the same way as the tuples."""
    return (np.asarray(project, np.int64) << 40) | (np.asarray(x, np.int64) << 20) | np.asarray(y, np.int64)


@dataclass(frozen=True)
class PatchId:
    project: int
    x: int
    y: int
    row: int
    col: int


class PatchIndex:
    def __init__(self, directory: Path, device: str | None = None):
        self.dir = Path(directory)
        self.meta: dict[str, object] = json.loads((self.dir / "meta.json").read_text())
        self.tiles: NDArray[np.int32] = np.load(self.dir / "tiles.npy")
        self.T = len(self.tiles)
        self.keys = key_of(self.tiles[:, 0], self.tiles[:, 1], self.tiles[:, 2])
        self.vectors = np.memmap(self.dir / "patches.f16", np.float16, "r", shape=(self.T, PER, DIM))
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.coarse: torch.Tensor | None = None
        self.basis: NDArray[np.float32] | None = None  # (DIM, coarse dim) orthonormal
        self.centre: NDArray[np.float32] | None = None
        self.scale = 1.0
        self._file: int | None = None
        # every GPU operation runs on this one thread: PyTorch's MPS backend starts afresh in each thread that uses it, which cost seconds per request
        self.worker = ThreadPoolExecutor(1)
        if (self.dir / "coarse.i8").exists():
            self.load_coarse()
        # which building lies under each patch (`python -m vector_search.labels`), when the files are there
        self.labeled: torch.Tensor | None = None
        self.unlabeled: torch.Tensor | None = None
        self.label_id: NDArray[np.int64] | None = None
        self.label_cover: NDArray[np.uint8] | None = None
        if (self.dir / "label_any.u8").exists():
            self.load_labels()

    # -- ids
    def row(self, p: PatchId) -> int:
        k = int(key_of(p.project, p.x, p.y))
        i = int(np.searchsorted(self.keys, k))
        if i >= self.T or self.keys[i] != k:
            raise KeyError(f"tile {p.project}/{p.x}/{p.y} is not in the index")
        if not (0 <= p.row < GRID and 0 <= p.col < GRID):
            raise KeyError("patch outside the tile")
        return i * PER + p.row * GRID + p.col

    def patch(self, row: int) -> PatchId:
        t, loc = divmod(int(row), PER)
        return PatchId(int(self.tiles[t, 0]), int(self.tiles[t, 1]), int(self.tiles[t, 2]), loc // GRID, loc % GRID)

    def vecs(self, rows: NDArray[np.int64]) -> NDArray[np.float32]:
        """Float32 vectors of global patch rows. Scattered rows are read with positional reads from a few threads at once: a disk answers
        many small reads in parallel much faster than one after the other, and a memory map would fault them in one by one."""
        rows = np.asarray(rows)
        out16 = np.empty((len(rows), DIM), np.float16)
        row_bytes = DIM * 2
        if len(rows) < 64:
            out16[:] = self.vectors.reshape(self.T * PER, DIM)[rows]
        else:
            fd = self._fd()
            order = np.argsort(rows)
            view = out16.view(np.uint8).reshape(len(rows), row_bytes)

            def read(chunk: NDArray[np.intp]) -> None:
                for i in chunk:
                    view[i] = np.frombuffer(os.pread(fd, row_bytes, int(rows[i]) * row_bytes), np.uint8)

            with ThreadPoolExecutor(READERS) as pool:
                list(pool.map(read, np.array_split(order, READERS * 4)))
        return out16.astype(np.float32)

    def _fd(self) -> int:
        if self._file is None:
            self._file = os.open(self.dir / "patches.f16", os.O_RDONLY)
        return self._file

    # -- the coarse copy
    def build_coarse(self, sample: int = 400_000, seed: int = 0, dim: int = COARSE_DIM) -> None:
        """PCA of a random sample of patches, then every patch as `dim` int8 values. Written next to the vectors."""
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(self.T * PER, min(sample, self.T * PER), replace=False))
        x = self.vecs(rows)
        centre = x.mean(0)
        _u, s, vt = np.linalg.svd(x[::4] - centre, full_matrices=False)
        basis = vt[:dim].T.astype(np.float32)  # (DIM, dim)
        z = (x - centre) @ basis
        scale = float(127 / np.percentile(np.abs(z), 99.99))
        out = np.memmap(self.dir / "coarse.i8", np.int8, "w+", shape=(self.T * PER, dim))
        flat = self.vectors.reshape(self.T * PER, DIM)
        for a in range(0, self.T * PER, CHUNK):
            c = flat[a : a + CHUNK].astype(np.float32)
            out[a : a + len(c)] = np.clip(np.rint((c - centre) @ basis * scale), -127, 127).astype(np.int8)
        out.flush()
        np.savez(self.dir / "coarse.npz", basis=basis, centre=centre, scale=scale, explained=float((s[:dim] ** 2).sum() / (s**2).sum()))
        self.load_coarse()

    def load_coarse(self) -> None:
        z = np.load(self.dir / "coarse.npz")
        basis: NDArray[np.float32] = z["basis"]
        self.basis, self.centre, self.scale = basis, z["centre"], float(z["scale"])
        raw = np.memmap(self.dir / "coarse.i8", np.int8, "r", shape=(self.T * PER, basis.shape[1]))
        self.coarse = torch.from_numpy(np.array(raw)).to(self.device)  # pyright: ignore[reportUnknownMemberType]  # torch.from_numpy takes an untyped ndarray

    def load_labels(self) -> None:
        shape = (self.T * PER,)
        any_cover = np.fromfile(self.dir / "label_any.u8", np.uint8).reshape(shape)
        self.labeled = torch.from_numpy(any_cover >= LABEL_MIN).to(self.device)  # pyright: ignore[reportUnknownMemberType]  # torch.from_numpy takes an untyped ndarray
        self.unlabeled = torch.from_numpy(any_cover == 0).to(  # pyright: ignore[reportUnknownMemberType]  # torch.from_numpy takes an untyped ndarray
            self.device
        )  # not a pixel of a label in it: a patch a label only touches is neither
        self.label_id = np.memmap(self.dir / "label_id.i64", np.int64, "r", shape=shape)
        self.label_cover = np.memmap(self.dir / "label_cover.u8", np.uint8, "r", shape=shape)

    def building_at(self, row: int) -> tuple[int, float]:
        """The OSM id of the building that covers most of a patch (0 for none) and the share of the patch it covers."""
        if self.label_id is None or self.label_cover is None:
            return 0, 0.0
        return int(self.label_id[row]), float(self.label_cover[row]) / 255

    def warm(self) -> None:
        """One throwaway search, so the first real one does not pay for the GPU's kernel compilation and a cold disk cache."""
        rng = np.random.default_rng(0)
        w = rng.normal(size=DIM).astype(np.float32)
        self.top(w, 0.0)
        self.fit(rng.choice(self.T * PER, 8, replace=False), np.array([], np.int64))

    # -- search
    def fit(self, pos: NDArray[np.int64], neg: NDArray[np.int64], seed: int = 0) -> tuple[NDArray[np.float32], float]:
        """Weights and bias of the probe: `pos` and `neg` are patch rows."""
        rng = np.random.default_rng(seed)
        bg = rng.choice(self.T * PER, BACKGROUND, replace=False)
        bg = np.setdiff1d(bg, np.concatenate([pos, neg]))
        X = np.concatenate([self.vecs(pos), self.vecs(neg), self.vecs(bg)] if len(neg) else [self.vecs(pos), self.vecs(bg)])
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg) + len(bg))]
        w = np.r_[np.full(len(pos), 1.0), np.full(len(neg), 1.0), np.full(len(bg), 0.2)]
        w[y == 1] *= w[y == 0].sum() / w[y == 1].sum()
        clf = LogisticRegression(C=1.0, max_iter=300).fit(X, y, sample_weight=w)
        return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])

    def best_on_cpu(self, approx: torch.Tensor, keep: torch.Tensor | None, want: int) -> torch.Tensor | None:
        """The `want` highest scores among the kept patches, found without sorting all of them: a cut-off from a random sample lets a few times
        `want` through and only those are ranked. None when the sample was too thin, or too few patches passed, for the answer to be exact."""
        n = approx.shape[0]
        idx = torch.randint(0, n, (SAMPLE,), generator=torch.Generator().manual_seed(0))
        if keep is not None:
            idx = idx[keep[idx]]
        pool = n if keep is None else int(keep.sum())
        if len(idx) < 1000 or pool <= 4 * want:
            return None
        cut = torch.kthvalue(approx[idx], max(1, int((1 - 4 * want / pool) * len(idx)))).values
        passed = approx >= cut
        if keep is not None:
            passed &= keep
        rows = passed.nonzero().squeeze(1)
        if len(rows) < want:
            return None
        return rows[torch.topk(approx[rows], want).indices]

    def top(
        self, w: NDArray[np.float32], b: float, k: int = CANDIDATES, exclude: NDArray[np.int64] | None = None, labels: str = "all"
    ) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
        """The k patches with the highest logit, best first, as (rows, logits). `labels` limits them to the patches under a label
        ("labeled"), to those under none ("unlabeled"), or to all."""
        coarse, basis = self.coarse, self.basis
        if coarse is None or basis is None:
            raise RuntimeError("the coarse copy is not built (`python -m vector_search.build_coarse`)")
        dtype = torch.float32 if self.device == "cpu" else torch.float16  # half precision matmul is slow on the CPU
        wc = torch.from_numpy((basis.T @ w) * 1.0 / self.scale).to(self.device, dtype)  # pyright: ignore[reportUnknownMemberType]  # torch.from_numpy takes an untyped ndarray
        approx = torch.empty(coarse.shape[0], device=self.device, dtype=dtype)
        step = CPU_CHUNK if self.device == "cpu" else CHUNK
        for a in range(0, coarse.shape[0], step):
            approx[a : a + step] = coarse[a : a + step].to(dtype) @ wc
        keep = None
        if labels != "all":
            keep = self.labeled if labels == "labeled" else self.unlabeled
            if keep is None:
                raise RuntimeError("the label raster is not built (`python -m vector_search.labels`)")
        # excluded rows are dropped on the CPU afterwards: a GPU operation whose size follows the number of marks is compiled anew each time that number changes
        skip = np.asarray(exclude) if exclude is not None else np.empty(0, np.int64)
        want = min(k + len(skip), approx.shape[0])
        top = self.best_on_cpu(approx, keep, want) if self.device == "cpu" else None
        if top is None:
            if keep is not None:
                approx = approx.masked_fill(~keep, -1e4)
            top = torch.topk(approx, want).indices
            if keep is not None:
                top = top[keep[top]]  # a search with fewer matching patches than k still returns the masked ones, last
        cand = top.cpu().numpy()
        cand = cand[~np.isin(cand, skip)]
        exact = self.vecs(cand) @ w + b
        order = np.argsort(-exact)
        return cand[order], exact[order]
