import ast
import sys
from pathlib import Path

WORKER = Path(__file__).parents[1] / "src" / "training" / "hot_worker"

# what the pod has: the packages that train_worker.py installs, and postprocess_vector.py next to the package. Nothing of this repository. pyarrow comes with datasets.
ALLOWED = {
    "cv2", "datasets", "huggingface_hub", "numpy", "postprocess_vector", "pyarrow", "rasterio", "shapely", "timm", "torch", "transformers",
}  # fmt: skip


def test_the_worker_imports_only_what_the_pod_has() -> None:
    for path in sorted(WORKER.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            else:
                continue
            for name in names:
                top = name.split(".")[0]
                assert top in ALLOWED or top in sys.stdlib_module_names, f"{path.name} imports {name}, which the pod does not have"


def test_the_pack_for_the_pod_holds_the_worker_and_its_watershed() -> None:
    import io
    import tarfile

    from training.launch import bundle

    with tarfile.open(fileobj=io.BytesIO(bundle())) as tar:
        names = set(tar.getnames())
    assert {
        "train_worker.py",
        "postprocess_vector.py",
        "hot_worker/cli.py",
        "hot_worker/__init__.py",
        "training/sweep.py",
        "training/hot_worker/tune.py",
    } <= names  # sweep_worker.py imports training.sweep
