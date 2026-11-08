"""The scripts that run on a pod have their dependencies in their own header: whatever they import, directly or through the code shipped with them, has to be named there (a pod has nothing else)."""

import ast
import io
import re
import sys
import tarfile
from pathlib import Path

import pytest

from training import launch, ship_pod

ROOTS = {"training", "predictions", "inference", "pipeline", "hot_worker", "postprocess_vector"}  # the packages of this repository
DISTRIBUTIONS = {  # the import names that are not the name of their package
    "PIL": "pillow",
    "cv2": "opencv-python-headless",
    "skimage": "scikit-image",
    "segmentation_models_pytorch": "segmentation-models-pytorch",
    "efficientnet_pytorch": "efficientnet-pytorch",
}
SCRIPTS = ("train_worker.py", "sweep_worker.py", "predict_worker.py", "score_worker.py", "upload_worker.py", "ship_worker.py")


def shipped(tmp_path: Path) -> Path:
    here = Path(ship_pod.__file__).parent
    more = {"ship_worker.py": here / "ship_worker.py", "training/ship.py": here / "ship.py", "training/publish.py": here / "publish.py"}
    with tarfile.open(fileobj=io.BytesIO(launch.bundle(more))) as tar:
        tar.extractall(tmp_path, filter="data")
    return tmp_path


def declared(script: Path) -> set[str]:
    text = script.read_text()
    found = re.search(r"^# dependencies = \[(.*)\]$", text, re.MULTILINE)
    assert found, f"{script.name} has no dependencies in its header"
    return {re.split(r"[<>=!~ ]", item.strip().strip('"'))[0].lower().replace("_", "-") for item in found.group(1).split(",")}


def module_file(root: Path, name: str) -> Path | None:
    parts = name.split(".")
    for candidate in (root.joinpath(*parts).with_suffix(".py"), root.joinpath(*parts, "__init__.py")):
        if candidate.exists():
            return candidate
    return None


def imports_of(root: Path, file: Path) -> tuple[set[str], set[Path]]:
    """The third-party packages a file imports (anywhere in it, a function included) and the files of the bundle it imports."""
    tree = ast.parse(file.read_text())
    package = file.relative_to(root).parent.parts
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = (
                ".".join(package[: len(package) - node.level + 1] + ((node.module,) if node.module else ()))
                if node.level
                else node.module or ""
            )
            names += [base, *(f"{base}.{alias.name}" for alias in node.names)]
    third_party: set[str] = set()
    files: set[Path] = set()
    for name in names:
        top = name.split(".")[0]
        if (target := module_file(root, name)) is not None:
            files.add(target)
        elif top not in ROOTS and top not in sys.stdlib_module_names and top:
            third_party.add(DISTRIBUTIONS.get(top, top.lower().replace("_", "-")))
    return third_party, files


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_pod_script_names_everything_it_imports(script: str, tmp_path: Path) -> None:
    root = shipped(tmp_path)
    needed: set[str] = set()
    seen: set[Path] = set()
    todo = [root / script]
    while todo:
        file = todo.pop()
        if file in seen:
            continue
        seen.add(file)
        third_party, files = imports_of(root, file)
        needed |= third_party
        todo += sorted(files)
    missing = sorted(needed - declared(root / script))
    assert not missing, f"{script} imports {missing}, which its header does not name"
