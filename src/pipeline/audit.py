"""Add the audit's `ignore.parquet` to a dataset version and write the result as the next version.

Reads `SOURCE` (the version `generate-dataset` wrote), copies its tile files, and replaces its `ignore.parquet` with the areas that the audit of its
labels finds, with a weight for each loss (`pipeline.ignore`, `pipeline.steps.audit`). The output in `build/v<version>` is a dataset version in
the layout of `pipeline.layout`, ready for `upload-dataset`. The audit takes about 10 minutes and needs the hub (the predictions of 4 models).

    uv run audit-dataset
"""

import argparse
import shutil
from collections.abc import Callable
from pathlib import Path

from pipeline.dataset import dataset
from pipeline.export import finish_version, write_card
from pipeline.layout import Manifest
from pipeline.steps.audit import run as audit_run

WORKERS = 5  # projects audited at a time, each in a process of its own that holds the predictions of 4 models (about 1 GB)
SOURCE = Path("build/v1.0")
BUILD = Path("build")
VERSION = 1.1


def write_ignore(version_dir: Path) -> None:
    audit_run.write(version_dir, WORKERS)


def run(source: Path = SOURCE, build: Path = BUILD, version: float = VERSION, audit: Callable[[Path], None] = write_ignore) -> Manifest:
    """Write version `version` to `build/v<version>`: `source` with the `ignore.parquet` of the audit. Returns the manifest."""
    if not (source / "manifest.json").is_file():
        raise SystemExit(f"{source} not found: run generate-dataset first")
    ds = dataset(str(source))
    out_dir = build / f"v{version}"
    shutil.copytree(source / "tiles", out_dir / "tiles")
    manifest = finish_version(out_dir, ds, ["audit"], version)  # the audit reads this version, so it needs the manifest
    audit(out_dir)
    write_card(out_dir, manifest)  # again, now that the version has the new ignore.parquet
    print(f"wrote version {version} ({manifest['dataset']['tiles']} tiles) to {out_dir}")
    return manifest


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    run()


if __name__ == "__main__":
    main()
