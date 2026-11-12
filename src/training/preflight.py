"""What is checked before anything is billed: the Hugging Face token and what it may reach, the dataset, the licence of the encoder, the name of the model."""

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Sequence
from pathlib import Path

from predictions.format import BASELINE, METRICS_REPO
from training import publish
from training.hot_worker import recipe
from training.hot_worker.config import ENCODERS
from training.js import JSON, dig, string
from training.runpod import Log, log

COLUMNS = ("project_id", "tile_x", "tile_y", "image", "labels")  # pipeline.layout.SCHEMA
SPLITS = (recipe.TRAIN_SPLIT, recipe.VAL_SPLIT, recipe.TEST_SPLIT)


def hf_token() -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    file = Path("~/.cache/huggingface/token").expanduser()
    if file.exists():
        return file.read_text().strip()
    raise SystemExit(
        "error: no HF token: set HF_TOKEN or run `hf auth login` (needs read on the dataset, the gated DINOv3 licence and write on the three repos a run writes to)"
    )


def hf_get(url: str, token: str | None, method: str = "GET") -> tuple[int, bytes]:
    call = urllib.request.Request(url, method=method, headers={"Authorization": f"Bearer {token}"} if token else {})
    with urllib.request.urlopen(call, timeout=30) as reply:
        return reply.status, reply.read()


def dataset_id(link: str) -> str:
    """`user/name` from a link to a dataset or the id itself."""
    found = re.match(r"^(?:https?://)?(?:www\.)?(?:huggingface\.co/)?(?:datasets/)?([\w.-]+/[\w.-]+?)(?:/.*)?$", link.strip())
    if not found:
        raise SystemExit(f"error: can't read a dataset id from {link!r}")
    return found.group(1)


def fail(message: str) -> SystemExit:
    return SystemExit(f"error: {message}")


def commits_of(token: str, hub: Sequence[str], dataset: str, revision: str) -> dict[str, str]:
    """The commit of the dataset at its tag and of the context datasets at their main: the commits the model records."""
    found: dict[str, str] = {}
    for name in hub:
        try:
            _, body = hf_get(f"https://huggingface.co/api/datasets/{name}" + (f"/revision/{revision}" if name == dataset else ""), token)
        except urllib.error.HTTPError as error:
            raise fail(f"no access to dataset {name} ({error.code}): check the link / token") from error
        sha = string(dig(json.loads(body), "sha"))
        if not sha:
            raise fail(f"the hub gave no commit for dataset {name}")
        found[name] = sha
    return found


def tile_splits(token: str, dataset: str, revision: str) -> set[str]:
    """The splits whose tile files (`tiles/<split>-*.parquet`) the dataset version has: the dataset card's `configs` can lack a split that has files."""
    _, body = hf_get(f"https://huggingface.co/api/datasets/{dataset}/tree/{revision}/tiles", token)
    listing: JSON = json.loads(body)
    names = [dig(entry, "path") for entry in (listing if isinstance(listing, list) else [])]
    return {m.group(1) for n in names if isinstance(n, str) and (m := re.fullmatch(r"tiles/(\w+)-\d+\.parquet", n))}


def check_layout(token: str, dataset: str, revision: str, say: Log) -> None:
    """Best effort: catch wrong column names and missing splits before paying for a GPU."""
    try:
        _, body = hf_get(f"https://datasets-server.huggingface.co/splits?dataset={dataset}", token)
        splits = dig(json.loads(body), "splits")
        pairs = [
            (c, n)
            for s in (splits if isinstance(splits, list) else [])
            if isinstance(c := dig(s, "config"), str) and isinstance(n := dig(s, "split"), str)
        ]
        config = pairs[0][0]
        have = tile_splits(token, dataset, revision)
        _, body = hf_get(f"https://datasets-server.huggingface.co/info?dataset={dataset}&config={config}", token)
        features: JSON = dig(json.loads(body), "dataset_info", "features")
        if not isinstance(features, dict):
            raise TypeError("no dataset_info.features")
        if missing := [c for c in COLUMNS if c not in features]:
            raise fail(f"dataset columns {sorted(features)} lack {missing}: not the pipeline.layout format")
        if lacking := [s for s in SPLITS if s not in have]:
            raise fail(f"no {lacking[0]!r} split (has {sorted(have)})")
        say(f"HF: columns ok, splits {sorted(have)}")
    except (urllib.error.URLError, ValueError, TypeError, IndexError, KeyError) as error:
        say(f"HF: couldn't pre-check columns/splits ({type(error).__name__}); the worker will check after the download")


def check_baseline(token: str, revision: str, say: Log) -> None:
    """The results of a model are compared with the baseline, whose tile scores on the benchmark of the dataset version have to be in the metrics repo: checked before a GPU is rented, not after the training."""
    url = f"https://huggingface.co/datasets/{METRICS_REPO}/resolve/main/models/{BASELINE}/tile_scores/{revision}.parquet"
    try:
        hf_get(url, token, "HEAD")
    except urllib.error.HTTPError as error:
        raise fail(
            f"the baseline {BASELINE} has no scores on the benchmark {revision} in {METRICS_REPO} ({error.code}): ship it on {revision} first"
        ) from error
    say(f"HF: the baseline {BASELINE} has scores on {revision}")


def check_hf(dataset: str, token: str, revision: str, context: str | None, name: str, say: Log = log) -> tuple[str, str | None]:
    """The token (and that it may write to what a run writes to), the datasets, the licence and the name, before anything is billed; the dataset's and the context's commits."""
    publish.check_write_access(token)  # first: a run that cannot upload its model, scores and predictions at the end is wasted
    try:
        _, body = hf_get("https://huggingface.co/api/whoami-v2", token)
    except urllib.error.HTTPError as error:
        raise fail(f"HF token rejected ({error.code})") from error
    who: JSON = json.loads(body)
    say(f"HF: token of {dig(who, 'name')} ({dig(who, 'auth', 'accessToken', 'displayName') or 'unnamed token'})")
    hub = [s for s in [dataset, *(context or "").split(",")] if s]
    shas = commits_of(token, hub, dataset, revision)
    for encoder in ENCODERS:  # gated, each: the token's account must have accepted the licence of every one
        try:
            hf_get(f"https://huggingface.co/{encoder}/resolve/main/config.json", token, "HEAD")
        except urllib.error.HTTPError as error:
            raise fail(f"no access to the DINOv3 licence ({error.code}): accept the licence at https://huggingface.co/{encoder}") from error
    try:
        hf_get(f"https://huggingface.co/api/models/{publish.MODEL_REPO}/tree/main/{name}", token)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise fail(f"couldn't look in the model repo ({error.code})") from error
    else:
        raise fail(f"{publish.MODEL_REPO} already has a model called {name}")
    check_layout(token, dataset, revision, say)
    check_baseline(token, revision, say)
    return shas[dataset], ",".join(shas[s] for s in hub[1:]) or None
