"""Drop every tile of the Mexico hurricane projects, and of the other projects that are left out by name.

These are the "MEXICO ACAPULCO RECOVERY FROM HURRICANE OTIS 2023 - DAMAGED BUILDINGS" projects: 18 of them, 2,331 of the
72,363 tiles of v0. Their labels agree with the models' buildings far less than anywhere else in the dataset (instance F1
mostly 0.1 to 0.3, against 0.5 to 0.7 for most projects), so they are left out of the training data.

A project is one of these when its country is Mexico and its name has "hurricane" in it, which keeps the other Mexican
projects (Centro Poblado ...) and the hurricane projects of other countries. The projects of `LEFT_OUT` go too. The tile image and labels are not looked at:
whether a tile is dropped depends on its project alone. Confidence is 0.0 for a dropped tile and 1.0 for a kept one.

With `run-pipeline --keep-validation` the validation split (the golden set) is copied without running any step, so its tiles of
these projects stay.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np
from numpy.typing import NDArray

from pipeline.base import Building, StepResult, TileMeta
from pipeline.layout import ProjectEntry

COUNTRY = "Mexico"
KEYWORD = "hurricane"
LEFT_OUT = frozenset({22810, 16871})  # Mokwa Flooding 2025 Recovery, Nigeria (8 tiles) and Danisa village, Tana River, Kenya (51): not wanted


def is_mexico_hurricane(project: ProjectEntry) -> bool:
    """Whether a project of the manifest (`name`, `country`, ...) is one of the Mexico hurricane projects."""
    return project["country"] == COUNTRY and KEYWORD in project["name"].lower()


@dataclass(frozen=True)
class MexicoHurricaneFilter:
    """Pipeline step: drop the tiles of the projects in `project_ids`."""

    project_ids: frozenset[int]

    @classmethod
    def for_projects(cls, projects: Mapping[int, ProjectEntry]) -> Self:
        """The step for the Mexico hurricane projects and the `LEFT_OUT` ones among `projects`, those of a dataset version."""
        return cls(frozenset(project_id for project_id, project in projects.items() if is_mexico_hurricane(project) or project_id in LEFT_OUT))

    def __call__(self, image: NDArray[np.uint8], buildings: list[Building], meta: TileMeta) -> StepResult:
        drop = meta.project_id in self.project_ids
        return StepResult(buildings=buildings, confidence=0.0 if drop else 1.0, drop=drop)
