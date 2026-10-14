"""The loss weights of the projects, from project_weights.json (made by `project-weights`)."""

import json
from pathlib import Path

type Weights = tuple[float, float, float]  # interior, border, vector

NEUTRAL: Weights = (1.0, 1.0, 1.0)  # a project the file does not know counts in full


def load_project_weights(path: Path) -> dict[int, Weights]:
    """The weights of every project in the file."""
    projects = json.loads(path.read_text())["projects"]
    return {int(project): (p["weights"]["interior"], p["weights"]["border"], p["weights"]["vector"]) for project, p in projects.items()}
