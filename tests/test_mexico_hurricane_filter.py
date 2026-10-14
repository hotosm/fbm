import json
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from pipeline.base import Building, TileMeta
from pipeline.steps.mexico_hurricane_filter import MexicoHurricaneFilter, is_mexico_hurricane

IMAGE = np.zeros((256, 256, 3), np.uint8)
PROJECTS = {
    1: {"name": "MEXICO ACAPULCO RECOVERY FROM HURRICANE OTIS 2023 - DAMAGED BUILDINGS (18)", "country": "Mexico"},
    2: {"name": "MEXICO ACAPULCO RECOVERY FROM HURRICANE OTIS 2023 - DAMAGED BUILDINGS - (1)", "country": "Mexico"},
    3: {"name": "Centro Poblado Francisco I Madero", "country": "Mexico"},
    4: {"name": "Caribbean Response Hurricane Melissa 2025 Cuba (1)", "country": "Cuba"},
    5: {"name": "Mapping Buildings - Gigmoto, Catanduanes", "country": "Philippines"},
    22810: {"name": "Mokwa Flooding 2025 Recovery - Mapping Dam", "country": "Nigeria"},
    16871: {"name": "Danisa village, Tana River", "country": "Kenya"},
}


def meta(project_id: int) -> TileMeta:
    return TileMeta(project_id=project_id, tile_x=10, tile_y=20, width=256, height=256)


def test_only_the_hurricane_projects_of_mexico_match():
    assert {i for i, p in PROJECTS.items() if is_mexico_hurricane(p)} == {1, 2}  # projects 22810 and 16871 are left out by their ids, not by their names


def test_the_step_is_made_for_the_matching_projects_of_a_version():
    assert MexicoHurricaneFilter.for_projects(PROJECTS).project_ids == frozenset({1, 2, 22810, 16871})
    assert MexicoHurricaneFilter.for_projects({}).project_ids == frozenset()


def test_a_tile_of_a_mexico_hurricane_project_is_dropped_with_its_labels_untouched():
    step = MexicoHurricaneFilter.for_projects(PROJECTS)
    labels = [Building(1, box(0, 0, 1, 1))]
    result = step(IMAGE, labels, meta(1))
    assert result.drop and result.confidence == 0.0 and result.buildings == labels


@pytest.mark.parametrize("project_id", [3, 4, 5, 99])
def test_every_other_tile_is_kept(project_id):
    result = MexicoHurricaneFilter.for_projects(PROJECTS)(IMAGE, [], meta(project_id))
    assert not result.drop and result.confidence == 1.0


def test_it_finds_the_twenty_projects_of_the_dataset():
    manifest = Path(__file__).parents[1] / "build" / "v0" / "manifest.json"
    if not manifest.exists():
        pytest.skip("build/v0 is not here")
    projects = {int(k): v for k, v in json.loads(manifest.read_text())["projects"].items()}
    found = MexicoHurricaneFilter.for_projects(projects).project_ids
    assert len(found) == 20 and sum(projects[p]["tiles"] for p in found) == 2331 + 8 + 51  # the 18 Mexico projects, 22810 and 16871


def test_it_is_the_first_default_step_of_the_pipeline():
    from pipeline.predictions import PredictionSet
    from pipeline.run import _name, default_steps

    steps = default_steps(PredictionSet(), PROJECTS)
    assert _name(steps[0]) == "mexico_hurricane_filter"
    assert isinstance(steps[0], MexicoHurricaneFilter) and steps[0].project_ids == frozenset({1, 2, 22810, 16871})
