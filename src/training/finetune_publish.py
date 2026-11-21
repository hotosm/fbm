"""What `finetune-publish-on-pod` does with a variant's results: check that the runs are on the split of the fine-tuning benchmark of the metrics repo, pack them as a change of it
(`finetune.pack`) and add the change to the repo, in one commit. A change that is in the repo is never overwritten."""

import json
from collections.abc import Sequence
from pathlib import Path

from finetune import pack, recipe
from predictions.format import METRICS_REPO
from predictions.score import Json

MODEL = "v1.1"  # the published decoder the fine-tuning benchmark fine-tunes
BENCHMARK = f"finetuning/{MODEL}/benchmark.json"
CHANGES = f"finetuning/{MODEL}/changes"
WRITES = (("dataset", METRICS_REPO),)  # what a fine-tuning run writes to


def hub_benchmark() -> dict[str, Json] | None:
    """The benchmark.json of the metrics repo, None while it has none."""
    from huggingface_hub.errors import EntryNotFoundError

    from predictions.models._common import hf_hub_download

    try:
        content: Json = json.loads(Path(hf_hub_download(METRICS_REPO, BENCHMARK, None, "dataset")).read_text())
    except EntryNotFoundError:
        return None
    if not isinstance(content, dict):
        raise SystemExit(f"{METRICS_REPO}/{BENCHMARK}: not a benchmark file")
    return content


def check_split() -> None:
    """Stop before anything is billed when the recipe cuts the projects other than the benchmark of the metrics repo does: the results would not be comparable."""
    hub = hub_benchmark()
    if hub is not None and (hub["pool_polygons"], hub["seed"]) != (recipe.POOL_POLYGONS, recipe.SEED):
        raise SystemExit(
            f"finetune.recipe cuts the pool at {recipe.POOL_POLYGONS} labels (seed {recipe.SEED}), the benchmark of {METRICS_REPO} at {hub['pool_polygons']} (seed {hub['seed']})"
        )


def publish(roots: Sequence[Path], change: str, description: str, out: Path) -> None:
    """Pack the runs in `roots` as the change `change` into `out`, and add it (and the benchmark.json, when the repo has none) to the metrics repo."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    existing = api.list_repo_files(METRICS_REPO, repo_type="dataset")
    if any(path.startswith(f"{CHANGES}/{change}/") for path in existing):
        raise SystemExit(f"{METRICS_REPO} has the change {change} already: not overwritten")
    folder = pack.pack(roots, MODEL, change, description, out, hub_benchmark())
    files = {f"{CHANGES}/{change}/{f.name}": f for f in sorted(folder.iterdir())}
    if BENCHMARK not in existing:
        files[BENCHMARK] = out / BENCHMARK
    api.create_commit(
        repo_id=METRICS_REPO,
        repo_type="dataset",
        operations=[CommitOperationAdd(path, str(f)) for path, f in files.items()],
        commit_message=f"fine-tuning {MODEL}: {change}",
    )
    print(f"https://huggingface.co/datasets/{METRICS_REPO}/tree/main/{CHANGES}/{change}")
