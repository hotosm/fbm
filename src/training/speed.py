"""How fast a healthy machine trains, so that a slow one is replaced: the `--min-sps` the training is started with."""

import json
import statistics
from collections.abc import Mapping
from pathlib import Path

from training.hot_worker import recipe as worker_recipe
from training.js import JSON
from training.runpod import PREFIX

# training samples/s of healthy pods with HEALTHY_RECIPE (2026-10-12). A bad host once trained at 0.3x; the windows cost the loader about twice what a tile did, so a healthy pod with
# few CPUs can be slower than the GPU is
HEALTHY_SPS: dict[str, int] = {"NVIDIA GeForce RTX 3090": 149, "NVIDIA GeForce RTX 4090": 229, "NVIDIA GeForce RTX 5090": 300}
# the architecture knobs that older config.jsons do not have, at what they were then
RECIPE_DEFAULTS: dict[str, int | str] = {
    "vit_size": 0, "taps": "", "token_pool": -1, "decoder_trunk": 2, "decoder_fusion": "blocks", "decoder_conv": "full", "decoder_norm": "gn",
    "decoder_act": "gelu", "decoder_convs": 2, "decoder_out": "full",
}  # fmt: skip
# what HEALTHY_SPS was measured with: the narrow decoder. The wide trunk (a decoder hidden of 256) trains at about half of it, so the table alone replaced healthy pods
HEALTHY_RECIPE: tuple[JSON, ...] = ("vits16", 128, 1, 512, 32, *RECIPE_DEFAULTS.values())
MIN_SAMPLES = 10  # steps a run needs to count as a measure: a slow host is stopped at its 3rd window


def recipe_of(config: Mapping[str, JSON]) -> tuple[JSON, ...]:
    """What decides samples/s on a given GPU. A run since v1.0 has no config.json key for the first three: they are in the worker's recipe."""
    defaults: dict[str, JSON] = {
        "encoder": "vits16",
        "decoder_hidden": worker_recipe.DECODER_HIDDEN,
        "decoder_fine": worker_recipe.DECODER_FINE,
        "img_size": None,
        "batch_size": None,
    }
    return (*(config.get(k, d) for k, d in defaults.items()), *(config.get(k, d) for k, d in RECIPE_DEFAULTS.items()))


def expected_sps(gpu: str, config: Mapping[str, JSON], runs: Path) -> float | None:
    """Samples/s of a healthy pod with this GPU on this run's recipe: the median over earlier runs of it on that GPU (their out/perf.jsonl in `runs`), else HEALTHY_SPS when the
    recipe is the one it was measured with; None when unknown."""
    seen: list[float] = []
    for out in runs.glob(f"{PREFIX}*/out"):
        try:
            if json.loads((out / "system.json").read_text()).get("gpu") != gpu or recipe_of(
                json.loads((out / "config.json").read_text())
            ) != recipe_of(config):
                continue
            rows = map(json.loads, (out / "perf.jsonl").read_text().splitlines())
            speeds = [p["samples_per_s"] for p in rows if p.get("kind") == "train" and p.get("samples_per_s")]
        except (OSError, ValueError, KeyError):
            continue
        if len(speeds) >= MIN_SAMPLES:
            seen.append(statistics.median(speeds))
    if seen:
        return statistics.median(seen)
    return HEALTHY_SPS.get(gpu) if recipe_of(config) == HEALTHY_RECIPE else None
